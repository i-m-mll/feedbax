use crate::studio_menu::require_project_window;
use serde::Deserialize;
use tauri::{ipc::Response, WebviewWindow};

/// A rectangle of a page's viewport, in CSS pixels, as `getBoundingClientRect()` gives it.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

/// A PNG of `rect` of a project window's webview as WebKit draws it, plots and canvases included, at the window's
/// pixel density. The picture reflects every change the page made before the call, so a layer that hides its own
/// highlight first is absent from it. Taking it moves no focus and orders no window.
#[tauri::command]
pub async fn capture_studio_region(window: WebviewWindow, rect: Rect) -> Result<Response, String> {
    require_project_window(&window)?;
    if !(rect.width > 0.0 && rect.height > 0.0) {
        return Err("A picture needs a region with an area".into());
    }
    snapshot(&window, rect).await.map(Response::new)
}

#[cfg(target_os = "macos")]
async fn snapshot(window: &WebviewWindow, rect: Rect) -> Result<Vec<u8>, String> {
    use block2::RcBlock;
    use objc2::{AnyThread, MainThreadMarker};
    use objc2_app_kit::{NSBitmapImageFileType, NSBitmapImageRep, NSImage};
    use objc2_core_foundation::{CGPoint, CGRect, CGSize};
    use objc2_foundation::{NSDictionary, NSError};
    use objc2_web_kit::{WKSnapshotConfiguration, WKWebView};
    use std::sync::mpsc;

    fn png(image: &NSImage) -> Result<Vec<u8>, String> {
        let cg = unsafe { image.CGImageForProposedRect_context_hints(std::ptr::null_mut(), None, None) }
            .ok_or("The picture has no bitmap")?;
        let bitmap = NSBitmapImageRep::initWithCGImage(NSBitmapImageRep::alloc(), &cg);
        let data = unsafe { bitmap.representationUsingType_properties(NSBitmapImageFileType::PNG, &NSDictionary::new()) }
            .ok_or("The picture could not be encoded")?;
        Ok(data.to_vec())
    }

    let (sender, receiver) = mpsc::channel::<Result<Vec<u8>, String>>();
    window
        .with_webview(move |platform| {
            let main = MainThreadMarker::new().expect("Wry runs with_webview on the main thread");
            let webview = unsafe { &*platform.inner().cast::<WKWebView>() };
            let zoom = unsafe { webview.pageZoom() };
            let configuration = unsafe { WKSnapshotConfiguration::new(main) };
            unsafe {
                configuration.setRect(CGRect::new(
                    CGPoint::new(rect.x * zoom, rect.y * zoom),
                    CGSize::new(rect.width * zoom, rect.height * zoom),
                ));
                configuration.setAfterScreenUpdates(true);
            }
            let completion = RcBlock::new(move |image: *mut NSImage, error: *mut NSError| {
                let outcome = match (unsafe { image.as_ref() }, unsafe { error.as_ref() }) {
                    (Some(image), _) => png(image),
                    (None, Some(error)) => Err(error.localizedDescription().to_string()),
                    (None, None) => Err("WebKit gave no picture".into()),
                };
                let _ = sender.send(outcome);
            });
            unsafe { webview.takeSnapshotWithConfiguration_completionHandler(Some(&configuration), &completion) };
        })
        .map_err(|error| error.to_string())?;
    tauri::async_runtime::spawn_blocking(move || receiver.recv())
        .await
        .map_err(|error| error.to_string())?
        .map_err(|_| "The window closed before its picture was taken".to_string())?
}

#[cfg(not(target_os = "macos"))]
async fn snapshot(_window: &WebviewWindow, _rect: Rect) -> Result<Vec<u8>, String> {
    Err("A picture of the window requires macOS".into())
}
