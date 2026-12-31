//! Every text of the app in every language.
//!
//! A text that lacks a translation does not compile.

use phocoto_core::Error;
use serde::{Deserialize, Serialize};

/// Languages of the app.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Language {
    Korean,
    English,
}

impl Language {
    pub(crate) const ALL: [Self; 2] = [Self::Korean, Self::English];

    /// The language of the desktop.
    pub(crate) fn of_system() -> Self {
        let locale = ["LC_ALL", "LC_MESSAGES", "LANG"]
            .iter()
            .filter_map(|name| std::env::var(name).ok())
            .find(|value| !value.is_empty())
            .unwrap_or_default();
        Self::of_locale(&locale)
    }

    /// Falls back to English for other languages, and to Korean when the locale
    /// says nothing about the user.
    fn of_locale(locale: &str) -> Self {
        let unknown = matches!(locale.split('.').next(), None | Some("" | "C" | "POSIX"));
        let is_korean = locale
            .split(['_', '.', '-', '@'])
            .next()
            .is_some_and(|code| code.eq_ignore_ascii_case("ko"));
        if unknown || is_korean {
            Self::Korean
        } else {
            Self::English
        }
    }

    /// Name of the language in the language itself.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Korean => "한국어",
            Self::English => "English",
        }
    }

    pub(crate) const fn strings(self) -> &'static Strings {
        match self {
            Self::Korean => &KOREAN,
            Self::English => &ENGLISH,
        }
    }
}

macro_rules! strings {
    ($($name:ident: $korean:literal | $english:literal,)*) => {
        /// The texts of one language.
        #[derive(Debug)]
        pub(crate) struct Strings {
            language: Language,
            $(pub(crate) $name: &'static str,)*
        }

        static KOREAN: Strings = Strings {
            language: Language::Korean,
            $($name: $korean,)*
        };
        static ENGLISH: Strings = Strings {
            language: Language::English,
            $($name: $english,)*
        };
    };
}

strings! {
    welcome: "Phocoto에 오신 것을 환영합니다" | "Welcome to Phocoto",
    welcome_text: "사진 폴더를 고르면 바로 볼 수 있습니다.\n사진은 이 컴퓨터에만 있고, 어디에도 업로드하지 않습니다." | "Choose a folder to see your photos right away.\nYour photos stay on this computer and are never uploaded.",
    choose_language: "언어" | "Language",
    choose_folder: "폴더 고르기" | "Choose a folder",
    use_pictures: "내 사진 폴더 열기" | "Open my Pictures folder",
    open_folder: "폴더 열기" | "Open folder",
    pinned: "즐겨찾기" | "Favourites",
    recent: "최근 폴더" | "Recent folders",
    pin: "즐겨찾기에 추가" | "Add to favourites",
    unpin: "즐겨찾기에서 빼기" | "Remove from favourites",
    settings: "설정" | "Settings",
    toggle_sidebar: "사이드바 열기/닫기" | "Show or hide the sidebar",
    loading: "불러오는 중…" | "Loading…",
    no_photos: "이 폴더에는 사진이 없습니다" | "There are no photos in this folder",
    no_photos_help: "왼쪽에서 다른 폴더를 고르거나 새 폴더를 여십시오." | "Pick another folder on the left or open a new one.",
    folder_unreadable: "폴더를 열 수 없습니다" | "This folder cannot be opened",
    folder_unreadable_help: "폴더가 옮겨졌거나 볼 권한이 없을 수 있습니다." | "It may have been moved, or you may not have permission to see it.",
    sort_name: "이름순" | "By name",
    sort_newest: "최신순" | "Newest first",
    sort_oldest: "오래된순" | "Oldest first",
    sort_largest: "용량 큰 순" | "Largest first",
    size: "크기" | "Size",
    back: "목록" | "All photos",
    previous: "이전 사진 (←)" | "Previous photo (←)",
    next: "다음 사진 (→)" | "Next photo (→)",
    zoom_in: "크게 (+)" | "Zoom in (+)",
    zoom_out: "작게 (-)" | "Zoom out (-)",
    fit: "화면에 맞추기 (0)" | "Fit to window (0)",
    fit_short: "맞춤" | "Fit",
    actual_size: "실제 크기 (1)" | "Actual size (1)",
    fullscreen: "전체 화면 (F)" | "Full screen (F)",
    leave_fullscreen: "전체 화면 끝내기 (Esc)" | "Leave full screen (Esc)",
    play_live: "사진을 누르고 있으면 움직입니다 (L)" | "Press and hold the photo to play it (L)",
    info: "사진 정보 (I)" | "Photo details (I)",
    edit: "편집" | "Edit",
    delete: "휴지통으로 옮기기 (Del)" | "Move to trash (Del)",
    details: "사진 정보" | "Photo details",
    info_name: "이름" | "Name",
    info_kind: "형식" | "Type",
    info_dimensions: "크기" | "Dimensions",
    info_bytes: "용량" | "File size",
    info_taken: "찍은 날짜" | "Taken",
    info_camera: "카메라" | "Camera",
    info_lens: "렌즈" | "Lens",
    info_exposure: "셔터 속도" | "Shutter speed",
    info_aperture: "조리개" | "Aperture",
    info_iso: "감도" | "ISO",
    info_focal_length: "초점 거리" | "Focal length",
    info_folder: "위치" | "Location",
    tab_adjust: "색감" | "Colour",
    tab_crop: "자르기" | "Crop",
    tab_background: "배경" | "Background",
    tab_size: "크기" | "Size",
    brightness: "밝기" | "Brightness",
    contrast: "선명한 대비" | "Contrast",
    saturation: "색 진하기" | "Colour strength",
    warmth: "따뜻한 색감" | "Warmth",
    sharpness: "또렷하게" | "Sharpness",
    reset: "처음 값으로" | "Reset",
    turn_left: "왼쪽으로 돌리기" | "Turn left",
    turn_right: "오른쪽으로 돌리기 (R)" | "Turn right (R)",
    flip_horizontal: "좌우 뒤집기" | "Flip left to right",
    flip_vertical: "상하 뒤집기" | "Flip top to bottom",
    turn_and_flip: "돌리기·뒤집기" | "Turn and flip",
    ratio: "비율" | "Shape",
    ratio_free: "자유롭게" | "Free",
    ratio_original: "원본 비율" | "Original",
    ratio_square: "정사각형" | "Square",
    straighten: "기울기 맞추기" | "Straighten",
    crop_help: "사진 위의 모서리를 끌어서 남길 부분을 정합니다." | "Drag the corners on the photo to choose what to keep.",
    remove_background: "배경 지우기" | "Remove background",
    remove_background_help: "사람이나 물건만 남기고 배경을 지웁니다. 이 컴퓨터 안에서만 처리합니다." | "Keeps the person or object and removes everything else. This happens on this computer only.",
    removing_background: "배경을 지우는 중…" | "Removing the background…",
    no_subject: "남길 대상을 찾지 못했습니다. 사람이나 물건이 잘 보이는 사진으로 다시 시도하십시오." | "Nothing to keep was found. Try a photo with a clearly visible person or object.",
    removal_unavailable: "배경 지우기에 필요한 파일이 없습니다. 앱을 다시 설치하십시오." | "Files needed to remove backgrounds are missing. Try installing the app again.",
    new_background: "새 배경" | "New background",
    background_transparent: "투명" | "Transparent",
    background_original: "원래 배경으로" | "Bring back the background",
    size_original: "원본 크기" | "Original size",
    size_large: "크게 · 긴 쪽 2560" | "Large · longest side 2560",
    size_medium: "보통 · 긴 쪽 1600" | "Medium · longest side 1600",
    size_small: "작게 · 긴 쪽 1080" | "Small · longest side 1080",
    size_custom: "직접 입력 (긴 쪽 px)" | "Custom (longest side in px)",
    size_result: "저장될 크기" | "Saved size",
    undo: "되돌리기 (Ctrl+Z)" | "Undo (Ctrl+Z)",
    redo: "다시 하기 (Ctrl+Shift+Z)" | "Redo (Ctrl+Shift+Z)",
    compare: "누르는 동안 원본 보기" | "Hold to see the original",
    file_type: "파일 형식" | "File type",
    type_jpeg: "JPEG · 작은 용량" | "JPEG · small file",
    type_png: "PNG · 압축 손실 없음" | "PNG · no compression loss",
    type_webp: "WebP · 압축 손실 없음, 더 작게" | "WebP · no compression loss, smaller",
    only_first_frame: "움직이는 사진은 첫 장면만 저장됩니다." | "Only the first picture of an animation is saved.",
    jpeg_is_opaque: "JPEG는 투명을 저장할 수 없어 흰색으로 채웁니다." | "JPEG cannot store transparency, so it is filled with white.",
    save_copy: "사본으로 저장" | "Save a copy",
    save_over: "원본에 덮어쓰기" | "Replace the original",
    saving: "저장하는 중…" | "Saving…",
    copy_label: "편집" | "edited",
    close_editor: "편집 끝내기" | "Close editor",
    cancel: "취소" | "Cancel",
    confirm_trash: "이 사진을 휴지통으로 옮기시겠습니까?" | "Move this photo to the trash?",
    confirm_trash_help: "나중에 휴지통에서 되살릴 수 있습니다." | "You can restore it from the trash later.",
    confirm_trash_action: "휴지통으로 옮기기" | "Move to trash",
    confirm_replace: "원본에 덮어쓰시겠습니까?" | "Replace the original photo?",
    confirm_replace_help: "편집 전 사진은 휴지통에 보관합니다." | "The unedited photo is kept in the trash.",
    replace_loss_jpeg: "화질이 조금 낮아지고, 별점 같은 정보는 지워집니다." | "Compressing it again lowers the quality a little, and some details such as ratings are removed.",
    replace_loss_png: "16비트 색은 8비트로 줄고, 별점 같은 정보는 지워집니다." | "16-bit colours are reduced to 8 bits, and some details such as ratings are removed.",
    replace_loss_webp: "파일이 훨씬 커질 수 있고, 별점 같은 정보는 지워집니다." | "The file can become much larger, and some details such as ratings are removed.",
    confirm_replace_action: "덮어쓰기" | "Replace",
    confirm_discard: "저장하지 않은 편집이 있습니다" | "You have unsaved edits",
    confirm_discard_help: "지금 나가면 편집한 내용이 사라집니다." | "They will be lost if you leave now.",
    confirm_discard_action: "저장하지 않고 나가기" | "Leave without saving",
    keep_editing: "계속 편집하기" | "Keep editing",
    moved_to_trash: "휴지통으로 옮겼습니다" | "Moved to the trash",
    replaced: "원본에 저장했습니다" | "Saved to the original",
    appearance: "화면 모드" | "Appearance",
    theme_system: "시스템 설정" | "Match system",
    theme_light: "밝게" | "Light",
    theme_dark: "어둡게" | "Dark",
    shortcuts: "단축키" | "Keyboard shortcuts",
    shortcut_browse: "이전·다음 사진" | "Previous and next photo",
    shortcut_zoom: "크게·작게" | "Zoom in and out",
    shortcut_fit: "화면에 맞추기·실제 크기" | "Fit to window, actual size",
    shortcut_fullscreen: "전체 화면" | "Full screen",
    shortcut_live: "Live Photo 재생" | "Play a Live Photo",
    shortcut_edit: "편집·돌리기" | "Edit, turn",
    shortcut_info: "사진 정보" | "Photo details",
    shortcut_delete: "휴지통으로 옮기기" | "Move to trash",
    shortcut_save: "사본 저장·되돌리기" | "Save a copy, undo",
    about: "앱 정보" | "About",
    about_text: "빠르고 쉬운 사진 앱 · MIT 또는 Apache-2.0" | "A fast and friendly photo app · MIT or Apache-2.0",
    problem_missing: "파일을 찾을 수 없습니다" | "The file cannot be found",
    problem_missing_help: "다른 곳으로 옮겼거나 이름이 바뀌었을 수 있습니다." | "It may have been moved or renamed.",
    problem_permission: "이 위치를 사용할 권한이 없습니다" | "You do not have permission to use this location",
    problem_permission_help: "파일과 폴더의 권한을 확인하십시오." | "Check the permissions of the file and its folder.",
    problem_disk_full: "저장 공간이 부족합니다" | "The disk is full",
    problem_disk_full_help: "필요 없는 파일을 지운 뒤 다시 시도하십시오." | "Delete files you do not need and try again.",
    problem_file: "파일을 읽거나 쓸 수 없습니다" | "The file cannot be read or written",
    problem_file_help: "디스크 연결을 확인하고 다시 시도하십시오." | "Check the connection of the disk and try again.",
    problem_unsupported: "열 수 없는 형식입니다" | "This file type is not supported",
    problem_unsupported_help: "JPEG, PNG, GIF, WebP, HEIC, AVIF 같은 사진 파일을 열 수 있습니다." | "Phocoto opens photos such as JPEG, PNG, GIF, WebP, HEIC and AVIF.",
    problem_damaged: "사진 파일이 손상됐습니다" | "This photo is damaged",
    problem_damaged_help: "원본이 있다면 다시 복사하거나 내려받으십시오." | "If you have the original, copy or download it again.",
    problem_too_large: "사진이 너무 커서 열 수 없습니다" | "This photo is too large to open",
    problem_too_large_help: "5억 화소까지 열 수 있습니다." | "Phocoto opens photos with up to 500 megapixels.",
    problem_memory: "메모리가 부족해서 사진을 열 수 없습니다" | "There is not enough memory to open this photo",
    problem_memory_help: "사진이 매우 큽니다. 다른 앱을 닫고 다시 시도하십시오." | "The photo is very large. Close other apps and try again.",
    problem_trash: "휴지통으로 옮기지 못했습니다" | "The photo could not be moved to the trash",
    problem_trash_help: "사진은 그대로 있습니다. 이 디스크에 휴지통이 없을 수 있습니다." | "The photo is unchanged. This disk may not have a trash.",
    problem_background: "배경을 지우지 못했습니다" | "The background could not be removed",
    problem_background_help: "다른 앱을 닫고 다시 시도하십시오." | "Close other apps and try again.",
}

impl Strings {
    pub(crate) fn photo_count(&self, count: usize) -> String {
        match (self.language, count) {
            (Language::Korean, _) => format!("사진 {count}장"),
            (Language::English, 1) => "1 photo".to_owned(),
            (Language::English, _) => format!("{count} photos"),
        }
    }

    pub(crate) fn saved_as(&self, name: &str) -> String {
        match self.language {
            Language::Korean => format!("저장했습니다 · {name}"),
            Language::English => format!("Saved · {name}"),
        }
    }

    /// What went wrong and what the user can do about it.
    pub(crate) fn problem(&self, error: &Error) -> (&'static str, &'static str) {
        use std::io::ErrorKind;
        match error {
            Error::Io(error) => match error.kind() {
                ErrorKind::NotFound => (self.problem_missing, self.problem_missing_help),
                ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem => {
                    (self.problem_permission, self.problem_permission_help)
                }
                ErrorKind::StorageFull | ErrorKind::QuotaExceeded => {
                    (self.problem_disk_full, self.problem_disk_full_help)
                }
                _ => (self.problem_file, self.problem_file_help),
            },
            Error::Unsupported => (self.problem_unsupported, self.problem_unsupported_help),
            Error::TooLarge { .. } => (self.problem_too_large, self.problem_too_large_help),
            Error::NotEnoughMemory => (self.problem_memory, self.problem_memory_help),
            Error::Trash(_) => (self.problem_trash, self.problem_trash_help),
            Error::Background(_) => (self.problem_background, self.problem_background_help),
            _ => (self.problem_damaged, self.problem_damaged_help),
        }
    }
}

/// Formats a file size with a fitting unit.
pub(crate) fn file_size(bytes: u64) -> String {
    let tenths = |unit: u64| {
        let value = (bytes * 10 + unit / 2) / unit;
        format!("{}.{}", value / 10, value % 10)
    };
    match bytes {
        0..1_000 => format!("{bytes} B"),
        1_000..999_500 => format!("{} KB", (bytes + 500) / 1_000),
        999_500..999_950_000 => format!("{} MB", tenths(1_000_000)),
        _ => format!("{} GB", tenths(1_000_000_000)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_size_should_use_a_readable_unit() {
        assert_eq!(
            [999, 1_499, 5_369_377, 2_000_000_000].map(file_size),
            ["999 B", "1 KB", "5.4 MB", "2.0 GB"],
            "at most one decimal place"
        );
    }

    #[test]
    fn of_locale_should_prefer_english_for_other_languages() {
        assert_eq!(
            ["ko_KR.UTF-8", "C.UTF-8", "en_GB.UTF-8", "de_DE.UTF-8"].map(Language::of_locale),
            [
                Language::Korean,
                Language::Korean,
                Language::English,
                Language::English
            ],
            "the choice can be changed on the first screen"
        );
    }

    #[test]
    fn photo_count_should_respect_the_singular() {
        assert_eq!(
            Language::English.strings().photo_count(1),
            "1 photo",
            "not 1 photos"
        );
    }

    #[test]
    fn problems_should_explain_what_to_do() {
        let missing = Error::from(std::io::Error::from(std::io::ErrorKind::NotFound));
        for language in Language::ALL {
            let (title, help) = language.strings().problem(&missing);
            assert!(!title.is_empty() && !help.is_empty(), "{language:?}");
        }
    }

    #[test]
    fn file_size_should_round_up_at_unit_boundaries() {
        assert_eq!(
            [999_600, 999_960_000].map(file_size),
            ["1.0 MB", "1.0 GB"],
            "avoids printing 1000 KB or 1000.0 MB"
        );
    }

    #[test]
    fn of_locale_should_match_exact_language_token() {
        assert_eq!(
            ["kok_IN.UTF-8", "ko-KR", "KO"].map(Language::of_locale),
            [Language::English, Language::Korean, Language::Korean],
            "Konkani must not be treated as Korean"
        );
    }
}
