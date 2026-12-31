<h1 align="center">
  <img src="assets/linux/io.github.cookiepiano.Phocoto.svg" width="128" alt="Phocoto 아이콘"><br>
  Phocoto
</h1>

<h3 align="center">사진을 빠르게 보고 간단히 편집하는 Linux 앱</h3>

<p align="center">
  폴더를 그대로 열어 HEIC, GIF, Live Photo까지 바로 봅니다.<br>
  배경 지우기도 내 컴퓨터 안에서 처리하고, 사진은 어디에도 업로드하지 않습니다.
</p>

<p align="center">
  <a href="#기능">기능</a> ·
  <a href="#설치">설치</a> ·
  <a href="#라이선스">라이선스</a> ·
  <a href="README.en.md">English</a>
</p>

![사진 목록, 왼쪽은 밝은 화면이고 오른쪽은 어두운 화면](docs/images/gallery-ko.webp)

<p align="center">
  <img src="docs/images/dancing-cat-ko.webp" width="49%" alt="춤추는 고양이 GIF 재생">
  <img src="docs/images/dancing-dog-ko.webp" width="49%" alt="춤추는 강아지 GIF 재생">
</p>

![배경 지우기](docs/images/background-ko.webp)

## 기능

- **폴더 그대로 보기**: 가져오기 과정 없이 사진 폴더를 바로 엽니다.
- **다양한 형식**: JPEG, PNG, HEIC, AVIF, PSD 등 30가지가 넘는 형식을 엽니다. 카메라 RAW는 파일에 든 미리보기를 보여 줍니다.
- **움직이는 사진**: GIF, WebP, APNG를 재생하고, 아이폰의 Live Photo는 소리까지 들려줍니다.
- **간단한 편집**: 사진을 자르고, 돌리고, 색감과 크기를 바꿉니다.
- **배경 지우기**: 사람이나 물건만 남기고 배경을 투명하게 하거나 단색으로 바꿉니다. 인터넷이 필요 없습니다.
- **안전한 저장**: 편집한 사진은 사본으로 저장합니다. 원본에 덮어쓰면 편집 전 사진을 휴지통에 보관합니다.

한국어와 영어, 밝은 화면과 어두운 화면을 지원합니다.

## 설치

Ubuntu 22.04, Debian 12, Fedora 36 이상의 Intel/AMD 64비트(x86_64) PC가 필요합니다. [Releases](../../releases)에서 파일을 내려받습니다.

- **Ubuntu, Debian**: 내려받은 폴더에서 `sudo apt install ./phocoto_*_amd64.deb`를 실행하고, 앱 메뉴에서 Phocoto를 엽니다. 지울 때는 `sudo apt remove phocoto`를 실행합니다.
- **그 밖의 배포판**: `tar.gz`의 압축을 풀고 `bin/phocoto`를 실행합니다. 앱 메뉴에는 등록되지 않습니다.

문제가 있으면 [Issues](../../issues)에 알려 주십시오.

<details>
<summary>단축키</summary>

| 키 | 하는 일 |
|---|---|
| `←` `→` | 이전/다음 사진 |
| `+` `-` | 크게/작게 |
| `0` / `1` | 화면에 맞추기 / 실제 크기 |
| `F` `F11` | 전체 화면 |
| `I` | 사진 정보 |
| `L` | Live Photo 재생 |
| `E` | 편집 |
| `R` | 오른쪽으로 돌리기 |
| `Ctrl+Z` / `Ctrl+Shift+Z` | 되돌리기 / 다시 하기 |
| `Ctrl+S` | 사본으로 저장 |
| `Ctrl+O` | 폴더 열기 |
| `Del` | 휴지통으로 옮기기 |
| `Esc` | 뒤로 |

</details>

<details>
<summary>지원 형식</summary>

| 종류 | 형식 |
|---|---|
| 일반 | JPEG, PNG, GIF, WebP, BMP, TIFF, ICO, SVG |
| 휴대전화와 새 형식 | HEIC/HEIF, AVIF, JPEG XL |
| 움직이는 사진 | GIF, WebP, APNG |
| 카메라 RAW | CR2, CR3, NEF, NRW, ARW, DNG, RAF, ORF, RW2, PEF, SRW 등 (파일에 든 미리보기를 보여 줍니다) |
| 그 밖 | PSD/PSB, TGA, QOI, PNM, DDS, HDR, EXR |

저장은 JPEG, PNG, WebP로 합니다.

</details>

<details>
<summary>직접 빌드하기</summary>

Rust 1.95 이상이 필요합니다.

```sh
cargo xtask model                        # 배경 지우기 모델 준비 (178MB 내려받기)
cargo build --release -p phocoto-matte   # 배경 지우기 프로그램
cargo run --release -p phocoto
cargo xtask package                      # dist/ 에 .deb 와 .tar.gz 만들기
```

</details>

## 라이선스

무료로 쓰고, 고치고, 다시 배포할 수 있습니다. [MIT](LICENSE-MIT)와 [Apache-2.0](LICENSE-APACHE) 중에서 고르면 됩니다.

함께 배포하는 모델, 글꼴, 라이브러리의 라이선스는 패키지의 `THIRD-PARTY-NOTICES.txt`에 있습니다. HEIC와 Live Photo에 쓰이는 HEVC와 H.264의 특허 사용권은 들어 있지 않으며, `--no-default-features`로 빼고 빌드할 수 있습니다.

<details>
<summary>화면에 나온 사진과 영상</summary>

- **사진**: [Margaret Barley](https://unsplash.com/photos/Qo51KwK1dKg), [Rula Sibai](https://unsplash.com/photos/-vq7mi4oF0s), [May Pamintuan](https://unsplash.com/photos/j9nfqTi5T5o), [Go Wild](https://unsplash.com/photos/V0yAek6BgGk), [Justin Leibow](https://unsplash.com/photos/ZJsseAxEcqM), [Paul Jarvis](https://unsplash.com/photos/NYDo21ssGao), [Alan Haverty](https://unsplash.com/photos/-XA-fTYYfV0), [Jerry Adney](https://unsplash.com/photos/_WiFMBRT7Aw), [Johnny Lam](https://unsplash.com/photos/63qfL0TciY8), [Jassy Onyae](https://unsplash.com/photos/1gBUXhf0PtA), [Alexander Shustov](https://unsplash.com/photos/OxzhYtL-00Y) ([Unsplash License](https://unsplash.com/license)), Chelsea (Stefan van der Walt, CC0)
- **고양이 영상**: VLAD PRO의 [벵골 고양이의 놀라운 재주 35가지](https://www.youtube.com/watch?v=q2xtVJ0Uh5k) ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/))
- **강아지 영상**: [Mixkit](https://mixkit.co/free-stock-video/black-and-white-border-collie-standing-on-its-hind-legs-50680/) ([Stock Video Free License](https://mixkit.co/license/#videoFree))

두 영상은 일부를 자르고 반복되게 바꿨습니다.

</details>
