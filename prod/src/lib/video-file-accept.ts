// Chrome can report no MIME type for QuickTime recordings with a .hevc suffix.
// The media probe still checks the actual container and decoder support.
export const VIDEO_FILE_ACCEPT = "video/*,.mkv,.webm,.mov,.mp4,.m4v,.hevc";
