//! Passagem direta de VRAM para VRAM entre duas GPUs (DMA pelo PCIe, sem a RAM).
//!
//! A GPU de destino aloca o buffer na própria VRAM e o exporta como dma-buf; a de origem o
//! importa e **escreve** nele no mesmo command buffer que produziu o dado. O destino nunca lê
//! da outra placa: nesta máquina a leitura pelo PCIe fica em ~1 GB/s contra até 9,6 da escrita.
//!
//! Só o sentido origem → destino existe aqui. Escrita P2P nos dois sentidos ao mesmo tempo
//! entre as duas CPUs pode travar a máquina (errata BDF83 do Xeon E5 v4).

use crate::device::{VulkanContext, VulkanDevice, VulkanPhysicalDevice};
use crate::resident_forward::Buf;
use ash::vk;
use std::os::fd::{AsRawFd, IntoRawFd, OwnedFd};

const DMA_BUF: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;

/// `LLAMA_RS_P2P=0` volta a passar a stream residual pela RAM.
pub(crate) fn pedido() -> bool {
    std::env::var("LLAMA_RS_P2P").map_or(true, |v| v != "0")
}

fn criar_buffer(
    d: &crate::ffi::Device,
    bytes: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
) -> Result<vk::Buffer, vk::Result> {
    let mut externo = vk::ExternalMemoryBufferCreateInfo::default().handle_types(DMA_BUF);
    let info = vk::BufferCreateInfo::default()
        .size(bytes)
        .usage(usage)
        .push_next(&mut externo);
    d.create_buffer(&info, None)
}

/// Aloca com `info` e liga ao `buffer`; em erro destrói o buffer (e a memória, se houver).
fn ligar(
    d: &crate::ffi::Device,
    buffer: vk::Buffer,
    size: vk::DeviceSize,
    info: &vk::MemoryAllocateInfo<'_>,
) -> Result<Buf, vk::Result> {
    let mem = d
        .allocate_memory(info, None)
        .inspect_err(|_| d.destroy_buffer(buffer, None))?;
    let buf = Buf { buffer, mem, size };
    if let Err(e) = d.bind_buffer_memory(buffer, mem, 0) {
        buf.destroy(d);
        return Err(e);
    }
    Ok(buf)
}

/// Buffer na VRAM de `phys`, com o dma-buf que a outra GPU importa.
pub(crate) fn exportar(
    ctx: &VulkanContext,
    phys: &VulkanPhysicalDevice,
    dev: &VulkanDevice,
    bytes: vk::DeviceSize,
) -> Result<(Buf, OwnedFd), vk::Result> {
    let externa = dev
        .memoria_externa
        .as_ref()
        .ok_or(vk::Result::ERROR_EXTENSION_NOT_PRESENT)?;
    let d = &dev.device;
    let buffer = criar_buffer(d, bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
    let req = d.get_buffer_memory_requirements(buffer);
    let props = ctx
        .instance
        .get_physical_device_memory_properties(phys.handle);
    let Some(tipo) = (0..props.memory_type_count).find(|&i| {
        req.memory_type_bits & (1 << i) != 0
            && props.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }) else {
        d.destroy_buffer(buffer, None);
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    };
    let mut dedicada = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    let mut exporta = vk::ExportMemoryAllocateInfo::default().handle_types(DMA_BUF);
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(tipo)
        .push_next(&mut dedicada)
        .push_next(&mut exporta);
    let buf = ligar(d, buffer, bytes, &info)?;
    let get = vk::MemoryGetFdInfoKHR::default()
        .memory(buf.mem)
        .handle_type(DMA_BUF);
    match externa.get_memory_fd(&get) {
        Ok(fd) => Ok((buf, fd)),
        Err(e) => {
            buf.destroy(d);
            Err(e)
        }
    }
}

/// O buffer exportado pela outra GPU, visto por `dev` como destino de cópia.
pub(crate) fn importar(
    dev: &VulkanDevice,
    fd: OwnedFd,
    bytes: vk::DeviceSize,
) -> Result<Buf, vk::Result> {
    let externa = dev
        .memoria_externa
        .as_ref()
        .ok_or(vk::Result::ERROR_EXTENSION_NOT_PRESENT)?;
    let d = &dev.device;
    let mut props = vk::MemoryFdPropertiesKHR::default();
    externa.get_memory_fd_properties(DMA_BUF, &fd, &mut props)?;
    let buffer = criar_buffer(d, bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
    let req = d.get_buffer_memory_requirements(buffer);
    let tipos = req.memory_type_bits & props.memory_type_bits;
    if tipos == 0 {
        d.destroy_buffer(buffer, None);
        return Err(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE);
    }
    let mut dedicada = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    let mut importa = vk::ImportMemoryFdInfoKHR::default()
        .handle_type(DMA_BUF)
        .fd(fd.as_raw_fd());
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(tipos.trailing_zeros())
        .push_next(&mut dedicada)
        .push_next(&mut importa);
    let buf = ligar(d, buffer, bytes, &info)?;
    // Importação bem-sucedida: o descritor passou a ser do driver, que o fecha.
    let _ = fd.into_raw_fd();
    Ok(buf)
}

/// Barreira que entrega (`recebe = false`) ou recebe um buffer partilhado com a outra GPU.
fn trocar_dono(dev: &VulkanDevice, cmd: vk::CommandBuffer, buf: &Buf, recebe: bool) {
    let (de, para) = if recebe {
        (vk::QUEUE_FAMILY_FOREIGN_EXT, dev.queue_family)
    } else {
        (dev.queue_family, vk::QUEUE_FAMILY_FOREIGN_EXT)
    };
    let (src, dst) = if recebe {
        (vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_READ)
    } else {
        (vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::empty())
    };
    let b = vk::BufferMemoryBarrier::default()
        .src_access_mask(src)
        .dst_access_mask(dst)
        .src_queue_family_index(de)
        .dst_queue_family_index(para)
        .buffer(buf.buffer)
        .size(vk::WHOLE_SIZE);
    let tudo = vk::PipelineStageFlags::ALL_COMMANDS;
    dev.device.cmd_pipeline_barrier(
        cmd,
        tudo,
        tudo,
        vk::DependencyFlags::empty(),
        &[],
        &[b],
        &[],
    );
}

/// Na origem: copia o começo de `src` para `offset` do buffer importado.
pub(crate) fn gravar_envio(
    dev: &VulkanDevice,
    cmd: vk::CommandBuffer,
    src: vk::Buffer,
    importado: &Buf,
    offset: vk::DeviceSize,
    bytes: vk::DeviceSize,
) {
    let regiao = vk::BufferCopy::default().dst_offset(offset).size(bytes);
    dev.device
        .cmd_copy_buffer(cmd, src, importado.buffer, &[regiao]);
    trocar_dono(dev, cmd, importado, false);
}

/// No destino: copia de `offset` do buffer exportado para o começo de `dst`.
pub(crate) fn gravar_recebimento(
    dev: &VulkanDevice,
    cmd: vk::CommandBuffer,
    exportado: &Buf,
    dst: vk::Buffer,
    offset: vk::DeviceSize,
    bytes: vk::DeviceSize,
) {
    trocar_dono(dev, cmd, exportado, true);
    let regiao = vk::BufferCopy::default().src_offset(offset).size(bytes);
    dev.device
        .cmd_copy_buffer(cmd, exportado.buffer, dst, &[regiao]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{alloc_and_bind, alloc_and_bind_cached, create_buf};

    /// Grava com `f`, submete e espera.
    fn rodar(dev: &VulkanDevice, f: impl FnOnce(vk::CommandBuffer)) {
        let d = &dev.device;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(dev.cmd_pool)
            .command_buffer_count(1);
        let cmds = d.allocate_command_buffers(&info).unwrap();
        d.begin_command_buffer(cmds[0], &vk::CommandBufferBeginInfo::default())
            .unwrap();
        f(cmds[0]);
        d.end_command_buffer(cmds[0]).unwrap();
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        d.queue_submit(dev.queue, &[submit], vk::Fence::null())
            .unwrap();
        d.queue_wait_idle(dev.queue).unwrap();
        d.free_command_buffers(dev.cmd_pool, &cmds);
    }

    fn buf(
        ctx: &VulkanContext,
        phys: &VulkanPhysicalDevice,
        dev: &VulkanDevice,
        size: vk::DeviceSize,
        host: bool,
    ) -> Buf {
        let d = &dev.device;
        let uso = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let buffer = create_buf(d, size, uso).unwrap();
        let mem = if host {
            alloc_and_bind_cached(ctx, phys, d, buffer).unwrap()
        } else {
            alloc_and_bind(ctx, phys, d, buffer, false).unwrap()
        };
        Buf { buffer, mem, size }
    }

    /// Vai e confere, bit a bit, nos dois slots e do tamanho de um token ao de um bloco.
    #[test]
    fn dados_atravessam_as_gpus_sem_erro() {
        const SLOT: vk::DeviceSize = 8 << 20;
        let Ok(ctx) = VulkanContext::new() else {
            return;
        };
        let [pa, pb, ..] = ctx.amd_compute_devices() else {
            eprintln!("precisa de duas GPUs — pulando");
            return;
        };
        let a = VulkanDevice::create(&ctx, pa).unwrap();
        let b = VulkanDevice::create(&ctx, pb).unwrap();
        if a.memoria_externa.is_none() || b.memoria_externa.is_none() {
            eprintln!("sem dma-buf — pulando");
            return;
        }
        let (exportado, fd) = exportar(&ctx, pb, &b, SLOT * 2).unwrap();
        let importado = importar(&a, fd, SLOT * 2).unwrap();
        let (ha, va) = (
            buf(&ctx, pa, &a, SLOT, true),
            buf(&ctx, pa, &a, SLOT, false),
        );
        let (hb, vb) = (
            buf(&ctx, pb, &b, SLOT, true),
            buf(&ctx, pb, &b, SLOT, false),
        );
        let sem = vk::MemoryMapFlags::empty();
        let mut ma = a.device.map_memory(ha.mem, 0, SLOT, sem).unwrap();
        let mb = b.device.map_memory(hb.mem, 0, SLOT, sem).unwrap();

        for (i, bytes) in [8u64 << 10, 2 << 20, SLOT]
            .into_iter()
            .cycle()
            .take(60)
            .enumerate()
        {
            let off = SLOT * (i as u64 % 2);
            let n = (bytes / 4) as usize;
            let dados: Vec<u32> = (0..n as u32)
                .map(|x| x.wrapping_mul(2_654_435_761) ^ (i as u32 + 1).wrapping_mul(0x9E37_79B9))
                .collect();
            ma.escrever(&dados);
            let copia = [vk::BufferCopy::default().size(bytes)];
            rodar(&a, |c| {
                a.device.cmd_copy_buffer(c, ha.buffer, va.buffer, &copia);
            });
            let t = std::time::Instant::now();
            rodar(&a, |c| {
                gravar_envio(&a, c, va.buffer, &importado, off, bytes)
            });
            let dt = t.elapsed();
            rodar(&b, |c| {
                gravar_recebimento(&b, c, &exportado, vb.buffer, off, bytes)
            });
            rodar(&b, |c| {
                b.device.cmd_copy_buffer(c, vb.buffer, hb.buffer, &copia);
            });
            assert!(
                mb.ler::<u32>(n) == dados,
                "rodada {i}: {bytes} bytes diferentes"
            );
            if i >= 57 {
                eprintln!(
                    "P2P {} KiB: {:.0} µs, {:.2} GB/s",
                    bytes >> 10,
                    dt.as_secs_f64() * 1e6,
                    bytes as f64 / dt.as_secs_f64() / 1e9
                );
            }
        }
        for (d, bufs) in [(&a, [&importado, &ha, &va]), (&b, [&exportado, &hb, &vb])] {
            for x in bufs {
                x.destroy(&d.device);
            }
        }
    }
}
