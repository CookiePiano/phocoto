//! Builds the files for a release: a Debian package and a portable archive.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::{model, notices, output, run, workspace_root};

const APP_ID: &str = "io.github.cookiepiano.Phocoto";
const VERSION: &str = env!("CARGO_PKG_VERSION");

pub(crate) fn build() -> Result<()> {
    let root = workspace_root();
    model::prepare()?;
    run(
        root,
        "cargo",
        &[
            "build",
            "--release",
            "--locked",
            "--package=phocoto",
            "--package=phocoto-matte",
        ],
    )?;

    let dist = root.join("dist");
    let name = format!("phocoto-{VERSION}-linux-x86_64");
    let portable = dist.join(&name);
    let debian = dist.join("deb");
    for folder in [&portable, &debian] {
        if folder.exists() {
            fs::remove_dir_all(folder)?;
        }
    }

    let notices = notices::collect(root)?;
    stage(root, &portable, &notices)?;
    let archive = format!("{name}.tar.gz");
    run(
        &dist,
        "tar",
        &[
            "--create",
            "--gzip",
            "--sort=name",
            "--owner=0",
            "--group=0",
            "--numeric-owner",
            &format!("--file={archive}"),
            &name,
        ],
    )?;

    fs::create_dir_all(debian.join("DEBIAN"))?;
    fs::rename(&portable, debian.join("usr"))?;
    let control = control(&debian)?;
    fs::write(debian.join("DEBIAN/control"), control)?;
    set_modes(&debian)?;
    let package = format!("phocoto_{VERSION}_amd64.deb");
    run(
        &dist,
        "dpkg-deb",
        &[
            "--root-owner-group",
            "-Zxz",
            "-z6",
            "--build",
            "deb",
            &package,
        ],
    )?;
    fs::remove_dir_all(&debian)?;
    for file in [archive, package] {
        let path = dist.join(file);
        println!(
            "{} ({} MB)",
            path.display(),
            fs::metadata(&path)?.len() / 1_000_000
        );
    }
    Ok(())
}

/// Lays out all files the way they are installed below `/usr`.
fn stage(root: &Path, target: &Path, notices: &str) -> Result<()> {
    let model = model::output_path();
    let model_name = model.file_name().context("model has no name")?;
    let assets = root.join("assets/linux");
    let share = target.join("share");
    let documents = share.join("doc/phocoto");
    let files = [
        (
            root.join("target/release/phocoto"),
            target.join("bin/phocoto"),
        ),
        (
            root.join("target/release/phocoto-matte"),
            target.join("lib/phocoto/phocoto-matte"),
        ),
        (model.clone(), share.join("phocoto/models").join(model_name)),
        (
            assets.join(format!("{APP_ID}.desktop")),
            share.join(format!("applications/{APP_ID}.desktop")),
        ),
        (
            assets.join(format!("{APP_ID}.svg")),
            share.join(format!("icons/hicolor/scalable/apps/{APP_ID}.svg")),
        ),
        (
            assets.join(format!("{APP_ID}.metainfo.xml")),
            share.join(format!("metainfo/{APP_ID}.metainfo.xml")),
        ),
        (root.join("README.md"), documents.join("README.md")),
        (root.join("README.en.md"), documents.join("README.en.md")),
        (root.join("LICENSE-MIT"), documents.join("LICENSE-MIT")),
        (
            root.join("LICENSE-APACHE"),
            documents.join("LICENSE-APACHE"),
        ),
        (
            root.join("assets/linux/copyright"),
            documents.join("copyright"),
        ),
    ];
    for (from, to) in files {
        let parent = to.parent().context("no target folder")?;
        fs::create_dir_all(parent)?;
        fs::copy(&from, &to).with_context(|| format!("copying {}", from.display()))?;
    }
    fs::write(documents.join("THIRD-PARTY-NOTICES.txt"), notices)?;
    set_modes(target)
}

/// Makes the permissions independent of the umask of the person who builds.
#[cfg(unix)]
fn set_modes(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let is_folder = path.is_dir();
    if is_folder {
        for entry in fs::read_dir(path)? {
            set_modes(&entry?.path())?;
        }
    }
    let is_program = path
        .parent()
        .is_some_and(|folder| folder.ends_with("bin") || folder.ends_with("lib/phocoto"));
    let mode = if is_folder || is_program {
        0o755
    } else {
        0o644
    };
    fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_modes(_path: &Path) -> Result<()> {
    anyhow::bail!("packages can only be built on Linux")
}

fn control(debian: &Path) -> Result<String> {
    let mut glibc = (0, 0);
    for program in ["usr/bin/phocoto", "usr/lib/phocoto/phocoto-matte"] {
        glibc = glibc.max(needed_glibc(&fs::read(debian.join(program))?));
    }
    ensure!(glibc > (2, 0), "the programs do not name a glibc version");
    let sizes = output(debian, "du", &["--summarize", "--block-size=1K", "usr"])?;
    let sizes = String::from_utf8(sizes)?;
    let size = sizes.split_whitespace().next().context("no size")?;
    let (major, minor) = glibc;
    let version = debian_version(VERSION);
    Ok(format!(
        "Package: phocoto
Version: {version}
Architecture: amd64
Maintainer: CookiePiano <220297881+CookiePiano@users.noreply.github.com>
Homepage: https://github.com/CookiePiano/phocoto
Section: graphics
Priority: optional
Installed-Size: {size}
Depends: libc6 (>= {major}.{minor}), libgcc-s1, libvulkan1, libwayland-client0, libxkbcommon0
Recommends: mesa-vulkan-drivers | vulkan-icd, xdg-desktop-portal, pipewire-pulse | pulseaudio, libxkbcommon-x11-0, libx11-xcb1, libegl1, libxcursor1, libxi6
Description: fast and friendly photo viewer with simple editing
 Phocoto shows the photos and Live Photos in the folders you already have. It
 crops, turns, adjusts and resizes them, and removes their background without
 the internet.
"
    ))
}

/// Debian sorts `0.1.0~alpha` before `0.1.0`, but `0.1.0-alpha` after it.
fn debian_version(version: &str) -> String {
    version.replacen('-', "~", 1)
}

/// Finds the newest glibc version among the symbol versions of a program.
fn needed_glibc(program: &[u8]) -> (u32, u32) {
    let mut newest = (0, 0);
    for entry in program.split(|&byte| byte == 0) {
        let Some(rest) = entry.strip_prefix(b"GLIBC_").or_else(|| {
            entry
                .split(|&byte| byte == b'@')
                .skip(1)
                .find_map(|part| part.strip_prefix(b"GLIBC_"))
        }) else {
            continue;
        };
        let end = rest
            .iter()
            .position(|byte| !byte.is_ascii_digit() && *byte != b'.')
            .unwrap_or(rest.len());
        let Ok(version) = std::str::from_utf8(&rest[..end]) else {
            continue;
        };
        let mut numbers = version.split('.').map_while(|part| part.parse().ok());
        if let (Some(major), Some(minor)) = (numbers.next(), numbers.next()) {
            newest = newest.max((major, minor));
        }
    }
    newest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn set_modes_should_only_make_programs_executable() {
        use std::os::unix::fs::PermissionsExt;
        let folder = tempfile::tempdir().expect("temporary folder");
        let paths = ["bin", "bin/phocoto", "share", "share/README.md"].map(|name| {
            let path = folder.path().join(name);
            let is_folder = !name.contains('/');
            if is_folder {
                fs::create_dir(&path).expect("writable");
            } else {
                fs::write(&path, "").expect("writable");
            }
            fs::set_permissions(&path, fs::Permissions::from_mode(0o777)).expect("own file");
            path
        });
        set_modes(folder.path()).expect("own files");
        let modes = paths.map(|path| {
            let data = fs::metadata(path).expect("still there");
            data.permissions().mode() & 0o777
        });
        assert_eq!(
            modes,
            [0o755, 0o755, 0o755, 0o644],
            "nobody else may write, and only programs run"
        );
    }

    #[test]
    fn debian_version_should_sort_test_versions_before_the_release() {
        assert_eq!(
            ["0.1.0", "0.1.0-alpha.1"].map(debian_version),
            ["0.1.0", "0.1.0~alpha.1"],
            "a hyphen would make the alpha newer than the release"
        );
    }

    #[test]
    fn needed_glibc_should_compare_versions_as_numbers() {
        let program = b"\0GLIBC_2.9\0GLIBC_2.39\0GLIBC_2.2.5\0GLIBC_PRIVATE\0GLIBC_";
        assert_eq!(needed_glibc(program), (2, 39), "2.39 is newer than 2.9");
    }
}
