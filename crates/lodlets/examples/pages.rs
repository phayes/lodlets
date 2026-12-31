//! Compare page sizes on complete .lodlets files without requiring a GPU.
use anyhow::{Result, ensure};
use lodlets::{
    ModelFile,
    file::{MAGIC, container::Table},
    ranges::MemoryRanges,
};
use std::sync::Arc;

fn main() -> Result<()> {
    println!(
        "model,target_kib,pages,root_pages,root_gpu,all_gpu,vertex_rows,reused_rows,head,file"
    );
    for path in std::env::args_os().skip(1) {
        let file = ModelFile::read(&path)?;
        let label = std::path::Path::new(&path)
            .file_name()
            .unwrap()
            .to_string_lossy();
        for target in [64, 128, 256] {
            let mut bytes = Vec::new();
            file.write_with_page_bytes(&mut bytes, target << 10)?;
            ensure!(
                ModelFile::from_bytes(&bytes)? == file,
                "geometry differs after repacking"
            );
            if let Some(root) = std::env::var_os("LODLETS_PAGE_TRIALS") {
                use std::io::Write;
                let dir = std::path::Path::new(&root).join(target.to_string());
                std::fs::create_dir_all(&dir)?;
                std::fs::File::create_new(dir.join(label.as_ref()))?.write_all(&bytes)?;
            }
            let table = Table::decode(MAGIC, &bytes)?;
            let open = pollster::block_on(ModelFile::open(Arc::new(MemoryRanges(bytes.into()))))?;
            let pages = open.pages();
            let mut fixed = 0;
            let mut all = 0;
            let mut roots = 0;
            let mut count = 0;
            let mut shared = 0;
            for page in pages {
                if page.pinned {
                    roots += 1;
                    fixed += page.gpu_bytes();
                }
                all += page.gpu_bytes();
                count += page.vertex_count();
                shared += page.shared_vertices();
                let rows = pollster::block_on(page.read())?;
                ensure!(
                    rows.words.len() as u64 * 4 == page.gpu_bytes(),
                    "wrong page size"
                );
            }
            if pages.is_empty() {
                for (shape, lod) in open.layout().lods.iter().zip(open.lods()) {
                    let vertices = &open.vertices()[&shape.surface];
                    let color = usize::from(open.colors().contains_key(&shape.surface));
                    let n = vertices.len() + lod.grown.len();
                    count += n;
                    all += 4
                        * (1 + ((vertices.format().stride() + color) * n) as u64
                            + lod.lengths().iter().sum::<u64>());
                }
                roots = open.lods().len();
                fixed = all;
            }
            println!(
                "{label},{target},{},{roots},{fixed},{all},{count},{shared},{},{}",
                pages.len().max(roots),
                table.head,
                table.file_len()
            );
        }
    }
    Ok(())
}
