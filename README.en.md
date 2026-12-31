<h1 align="center">
  <img src="assets/linux/io.github.cookiepiano.Phocoto.svg" width="128" alt="Phocoto icon"><br>
  Phocoto
</h1>

<h3 align="center">A fast Linux app to view and lightly edit your photos</h3>

<p align="center">
  Opens your folders as they are, with HEIC, GIF and Live Photos.<br>
  Even background removal runs on your own computer, and nothing is ever uploaded.
</p>

<p align="center">
  <a href="#features">Features</a> ·
  <a href="#install">Install</a> ·
  <a href="#license">License</a> ·
  <a href="README.md">한국어</a>
</p>

![Photo list, light on the left and dark on the right](docs/images/gallery-en.webp)

<p align="center">
  <img src="docs/images/dancing-cat-en.webp" width="49%" alt="Playing a GIF of a dancing cat">
  <img src="docs/images/dancing-dog-en.webp" width="49%" alt="Playing a GIF of a dancing dog">
</p>

![Removing a background](docs/images/background-en.webp)

## Features

- **Your folders as they are**: opens a photo folder right away, with nothing to import.
- **Many formats**: opens more than 30, such as JPEG, PNG, HEIC, AVIF and PSD. For camera raw it shows the preview inside the file.
- **Moving photos**: plays GIF, WebP and APNG, and the Live Photos of an iPhone with their sound.
- **Simple editing**: crop, turn, adjust the colours and resize.
- **Background removal**: keeps the person or object and makes the rest transparent or a single colour. No internet needed.
- **Safe saving**: saves edited photos as copies. If you replace the original, the unedited photo is kept in the trash.

Available in Korean and English, with a light and a dark look.

## Install

Needs an Intel/AMD 64-bit (x86_64) PC with Ubuntu 22.04, Debian 12, Fedora 36 or later. Download a file from [Releases](../../releases).

- **Ubuntu, Debian**: run `sudo apt install ./phocoto_*_amd64.deb` in the download folder, then open Phocoto from the app menu. To remove it, run `sudo apt remove phocoto`.
- **Other distributions**: unpack the `tar.gz` and run `bin/phocoto`. It is not added to the app menu.

If something goes wrong, please tell us in [Issues](../../issues).

<details>
<summary>Keys</summary>

| Key | Action |
|---|---|
| `←` `→` | Previous/next photo |
| `+` `-` | Zoom in/out |
| `0` / `1` | Fit to window / actual size |
| `F` `F11` | Full screen |
| `I` | Photo details |
| `L` | Play a Live Photo |
| `E` | Edit |
| `R` | Turn right |
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / redo |
| `Ctrl+S` | Save a copy |
| `Ctrl+O` | Open a folder |
| `Del` | Move to trash |
| `Esc` | Back |

</details>

<details>
<summary>Supported files</summary>

| Kind | Formats |
|---|---|
| Common | JPEG, PNG, GIF, WebP, BMP, TIFF, ICO, SVG |
| Phones and new formats | HEIC/HEIF, AVIF, JPEG XL |
| Animations | GIF, WebP, APNG |
| Camera raw | CR2, CR3, NEF, NRW, ARW, DNG, RAF, ORF, RW2, PEF, SRW and more (shows the preview inside the file) |
| Others | PSD/PSB, TGA, QOI, PNM, DDS, HDR, EXR |

Photos are saved as JPEG, PNG or WebP.

</details>

<details>
<summary>Build it yourself</summary>

Needs Rust 1.95 or newer.

```sh
cargo xtask model                        # prepares the background removal model (178 MB download)
cargo build --release -p phocoto-matte   # background removal program
cargo run --release -p phocoto
cargo xtask package                      # writes the .deb and .tar.gz files to dist/
```

</details>

## License

Free to use, change and share, under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

The licenses of the bundled model, font and libraries are in `THIRD-PARTY-NOTICES.txt` inside the packages. A patent license for HEVC and H.264, which HEIC and Live Photos use, is not included. Build with `--no-default-features` to leave them out.

<details>
<summary>Photos and clips on the screenshots</summary>

- **Photos**: [Margaret Barley](https://unsplash.com/photos/Qo51KwK1dKg), [Rula Sibai](https://unsplash.com/photos/-vq7mi4oF0s), [May Pamintuan](https://unsplash.com/photos/j9nfqTi5T5o), [Go Wild](https://unsplash.com/photos/V0yAek6BgGk), [Justin Leibow](https://unsplash.com/photos/ZJsseAxEcqM), [Paul Jarvis](https://unsplash.com/photos/NYDo21ssGao), [Alan Haverty](https://unsplash.com/photos/-XA-fTYYfV0), [Jerry Adney](https://unsplash.com/photos/_WiFMBRT7Aw), [Johnny Lam](https://unsplash.com/photos/63qfL0TciY8), [Jassy Onyae](https://unsplash.com/photos/1gBUXhf0PtA), [Alexander Shustov](https://unsplash.com/photos/OxzhYtL-00Y) ([Unsplash License](https://unsplash.com/license)), Chelsea (Stefan van der Walt, CC0)
- **Cat clip**: [35 amazing tricks of a Bengal cat](https://www.youtube.com/watch?v=q2xtVJ0Uh5k) by VLAD PRO ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/))
- **Dog clip**: [Mixkit](https://mixkit.co/free-stock-video/black-and-white-border-collie-standing-on-its-hind-legs-50680/) ([Stock Video Free License](https://mixkit.co/license/#videoFree))

Both clips were cropped, shortened and made to loop.

</details>
