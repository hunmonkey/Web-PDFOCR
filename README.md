# PDFOCR

> A self-hosted web app that turns scanned PDFs into **searchable PDFs** (Korean + English OCR).
> The page image stays untouched; an invisible text layer is added on top.
> GPU-accelerated when available (CUDA / DirectML), with automatic CPU fallback.

**[English](#english) · [한국어](#한국어)**

![PDFOCR screen — a sample scanned document after conversion](docs/screenshots/result.png)

---

## English

### Why this exists

I lead general administration at a dental hospital in Busan, South Korea. Like most small hospitals and clinics here, we keep a large amount of paper: contracts, supplier documents and internal records. Once scanned, they become image-only PDFs that no one can search.

Commercial OCR software rarely handles Korean well at a price a small clinic can justify, and uploading contracts to a third-party cloud is not an option for us. So I built PDFOCR: it runs on our own server, and our administrative staff use it to turn scanned documents into searchable PDFs.

I am not a professional developer. This project is built to solve a real administrative problem, and I want to make it easy for other clinics and small offices to run it too.

### Features

- **Searchable PDFs without quality loss**: adds an invisible text layer and keeps the original page image. An optional mode re-renders pages to reduce file size.
- **Automatic hardware detection**: NVIDIA → CUDA, AMD/Intel → DirectML, otherwise CPU. The setup script picks the right runtime.
- **Upside-down scan correction**: reads the first page in four orientations and rotates the whole document to the best one (rotation only, no re-encoding).
- **Text export**: saves the recognized text as `txt`, `md` or `docx`.
- **In-browser OCR (experimental)**: the visitor's GPU (WebGPU) reads the text; the server only builds the final PDF.
- **Double-OCR warning**: warns when a PDF already has a text layer, to avoid duplicated text.
- **Login protection**: the default password must be changed on first login before anything else is usable.
- **Server folder mode**: drop PDFs into a shared folder and convert them from the web UI.

### Performance (measured)

| Environment | Speed (300 dpi) |
|---|---|
| RTX 5070 Ti (CUDA) | about 0.6 s per page (30 pages in 17 s) |
| CPU only, production server | about 0.5–1.7 s per page |

Memory use is capped at around 2 GB even for very long documents. Details: [docs/GUIDE.md](docs/GUIDE.md).

### Tech stack

| Area | Technology |
|---|---|
| Server | Python · FastAPI · Uvicorn · Jinja2 |
| OCR | RapidOCR + ONNX Runtime (CUDA / DirectML / CPU) |
| PDF | PyMuPDF · Pillow · python-docx |
| Browser OCR | PaddleOCR.js (WebGPU) |
| Deployment | Docker · Docker Compose |
| Tests | 68 regression tests (`tests/`) |

### Quick start

**Windows (local)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python scripts\setup.py          # installs the OCR runtime that matches this PC's GPU
python scripts\check_gpu.py      # confirms Korean OCR actually works
python -m uvicorn app.main:app --port 8000
```

Open `http://127.0.0.1:8000`.

**Docker (server)**

```bash
docker compose up -d --build
```

Default port `2222`. Edit the volume paths in `docker-compose.yml` for your server first.
The first login is `admin` / `admin`, and you must change the password before continuing.

### Roadmap

- [ ] Better accuracy for mixed Korean/English contracts and small print
- [ ] Per-page orientation detection (currently one orientation per document)
- [ ] Search across all converted documents in the web UI
- [ ] Image file input (JPG/PNG) in addition to PDF
- [ ] Linux/macOS setup guide and an English version of the user guide

### Contributing

Issues and pull requests are welcome, especially:

- OCR test samples (with personal information removed)
- Setup reports from different GPUs and operating systems
- Translations of the guide

Please run the tests before opening a pull request:

```bash
python -m pytest tests
```

### License

[MIT](LICENSE)

---

## 한국어

스캔한 PDF에서 한글과 영문을 읽어, **글자 검색이 되는 PDF**로 바꿔 주는 웹 프로그램입니다.
보이는 모습은 그대로 두고 눈에 보이지 않는 글자만 얹기 때문에, 변환 뒤에도 문서 모양이 달라지지 않습니다.

### 만든 이유

부산의 한 치과병원에서 총무행정을 맡고 있습니다. 병원에는 계약서, 거래처 서류, 내부 기록 같은 종이 문서가 많은데, 스캔해도 그림 파일일 뿐이라 검색이 되지 않았습니다.
한글을 잘 읽는 OCR 프로그램은 비싸고, 계약서를 외부 클라우드에 올리기도 어려워서 병원 서버에서 직접 돌아가는 도구를 만들었습니다.
지금은 병원 행정 직원들이 스캔한 문서를 검색 가능한 PDF로 바꾸는 데 쓰고 있습니다.

### 주요 기능

- **검색 가능한 PDF 만들기**: 원본 화질은 그대로 두고 투명한 글자 층만 얹습니다. 용량을 줄이는 방식도 고를 수 있습니다.
- **그래픽카드 자동 판별**: NVIDIA는 CUDA, AMD·Intel은 DirectML, 그 밖에는 CPU로 알아서 처리합니다.
- **뒤집힌 스캔본 바로 세우기**: 첫 쪽을 네 방향으로 읽어 보고 가장 잘 읽히는 방향으로 문서 전체를 돌립니다.
- **글자 파일 함께 저장**: 읽은 내용을 `txt` · `md` · `docx`로도 내보냅니다.
- **브라우저에서 읽기(시험 기능)**: 접속한 PC의 그래픽카드(WebGPU)로 글자를 읽고, 서버는 결과 PDF만 만듭니다.
- **이미 글자가 있는 PDF 경고**: 스캐너가 OCR한 파일을 다시 변환해 글자가 두 겹이 되는 일을 막습니다.
- **로그인 보호**: 첫 로그인 때 비밀번호를 바꾸기 전에는 다른 화면을 쓸 수 없습니다.

### 기술 스택

| 구분 | 사용 기술 |
|---|---|
| 서버 | Python · FastAPI · Uvicorn · Jinja2 |
| OCR | RapidOCR + ONNX Runtime (GPU / DirectML / CPU) |
| PDF 처리 | PyMuPDF · Pillow · python-docx |
| 브라우저 OCR | PaddleOCR.js (WebGPU) |
| 배포 | Docker · Docker Compose |

### 빠른 시작

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python scripts\setup.py          # 이 PC의 그래픽카드에 맞는 OCR 부품까지 설치
python -m uvicorn app.main:app --port 8000
```

브라우저에서 `http://127.0.0.1:8000` 으로 접속합니다.
서버에 올릴 때는 `docker compose up -d --build` 한 줄이면 됩니다.

### 더 알아보기

설치 단계별 설명, 화면 사용법, 성능 수치, 문제 해결 방법은 **[docs/GUIDE.md](docs/GUIDE.md)** 에 정리해 두었습니다.

### 함께 만들기

문제 제보(Issue)와 코드 제안(Pull Request)을 환영합니다. 개인정보를 지운 시험용 스캔 문서, 다른 그래픽카드·운영체제에서의 설치 후기도 큰 도움이 됩니다.

### 라이선스

[MIT](LICENSE)

---

만든 사람: [hunmonkey](https://github.com/hunmonkey)
