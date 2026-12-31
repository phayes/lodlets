//! Exercise the byte ranges sent over a loopback HTTP connection.
use lodlets::{
    ModelFile,
    file::{MAGIC, container::Table},
    ranges::{FileRanges, RangeFuture, RangeSource},
};
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    ops::Range,
    sync::{Arc, Mutex},
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(5);

/// The server records the ranges it actually served.
struct Http {
    socket: TcpListener,
    file: Vec<u8>,
    ranges: Mutex<Vec<Range<u64>>>,
}

impl Http {
    fn serve(&self, mut stream: TcpStream) -> io::Result<()> {
        stream.set_read_timeout(Some(WAIT))?;
        stream.set_write_timeout(Some(WAIT))?;
        let mut lines = BufReader::new(&stream).lines();
        assert_eq!(lines.next().unwrap()?, "GET /model.lodlets HTTP/1.1");
        let mut requested = None;
        for line in lines {
            let line = line?;
            if line.is_empty() {
                break;
            }
            if let Some(bytes) = line.strip_prefix("Range: bytes=") {
                let (first, last) = bytes.split_once('-').unwrap();
                let range = first.parse::<u64>().unwrap()..last.parse::<u64>().unwrap() + 1;
                assert!(requested.replace(range).is_none());
            }
        }
        let range = requested.expect("GET without a Range header");
        let len = self.file.len() as u64;
        assert!(range.start < range.end && range.end <= len && range.end - range.start < len);
        self.ranges.lock().unwrap().push(range.clone());
        let body = &self.file[range.start as usize..range.end as usize];
        write!(
            stream,
            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{len}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            range.start,
            range.end - 1,
            body.len()
        )?;
        stream.write_all(body)
    }

    fn get(&self, mut stream: TcpStream, range: Range<u64>) -> io::Result<Vec<u8>> {
        stream.set_read_timeout(Some(WAIT))?;
        stream.set_write_timeout(Some(WAIT))?;
        let last = range.end - 1;
        write!(
            stream,
            "GET /model.lodlets HTTP/1.1\r\nHost: {}\r\nRange: bytes={}-{last}\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n",
            self.socket.local_addr()?,
            range.start
        )?;
        let mut reader = BufReader::new(stream);
        let mut lines = (&mut reader).lines();
        assert_eq!(lines.next().unwrap()?, "HTTP/1.1 206 Partial Content");
        let expected = format!("Content-Range: bytes {}-{last}/", range.start);
        let length = range.end - range.start;
        let mut partial = false;
        for line in lines {
            let line = line?;
            if line.is_empty() {
                break;
            }
            partial |= line.starts_with(&expected);
        }
        assert!(partial);
        let mut body = vec![];
        reader.take(length + 1).read_to_end(&mut body)?;
        assert_eq!(body.len() as u64, length);
        Ok(body)
    }
}

impl RangeSource for Http {
    fn read(&self, range: Range<u64>) -> RangeFuture<'_> {
        Box::pin(async move {
            let client = TcpStream::connect_timeout(&self.socket.local_addr()?, WAIT)?;
            let (server, _) = self.socket.accept()?;
            std::thread::scope(|scope| {
                let worker = scope.spawn(|| self.serve(server));
                let bytes = self.get(client, range);
                worker.join().unwrap()?;
                bytes
            })
        })
    }
}

#[test]
fn two_requests_to_open_then_only_unread_levels() -> anyhow::Result<()> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/card.lodlets");
    let disk = ModelFile::read(&path)?;
    let local = pollster::block_on(ModelFile::open(Arc::new(FileRanges::open(&path)?)))?;
    let web = Arc::new(Http {
        socket: TcpListener::bind(("127.0.0.1", 0))?,
        file: std::fs::read(&path)?,
        ranges: Mutex::default(),
    });
    let table = Table::decode(MAGIC, &web.file)?;
    let streamed = pollster::block_on(ModelFile::open(web.clone()))?;
    assert_eq!(streamed, local);
    assert_eq!(streamed.layout(), disk.layout());
    assert_eq!(streamed.fingerprint(), disk.fingerprint());
    {
        let log = web.ranges.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert_eq!(log[0], 0..40);
        assert_eq!(log[1], 40..table.head);
    }
    for (part, expected) in streamed.voxels().iter().zip(disk.voxels()) {
        let Some(part) = part else {
            assert!(expected.is_none());
            continue;
        };
        let expected = expected.as_ref().unwrap();
        assert_eq!(part.describe(), expected.describe());
        for (level, loaded) in part.levels().iter().zip(expected.levels()).rev() {
            let mut bytes = vec![];
            pollster::block_on(level.read())?.decode(|chunk| bytes.extend_from_slice(chunk))?;
            assert_eq!(
                bytes,
                bytemuck::cast_slice::<_, u8>(loaded.words().unwrap())
            );
        }
    }
    let mut ranges = web.ranges.lock().unwrap();
    ranges.sort_unstable_by_key(|r| r.start);
    assert!(ranges.len() > 2);
    let mut end = 0;
    for range in &*ranges {
        assert_eq!(range.start, end, "gap or repeated read in {ranges:?}");
        end = range.end;
    }
    assert_eq!(end, table.file_len());
    assert_eq!(end, web.file.len() as u64);
    Ok(())
}
