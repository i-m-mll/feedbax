//! A picture of a region of a project window, as WebKit draws it, for an interface note.
//!
//! The page's elements marked `data-window-shell-capture="exclude"` (the notes layer) are left out of the picture.
//! While they are hidden, a frozen picture of the whole webview lies over it, so the user never sees the page
//! without them; they are shown again, and the cover removed, whether or not the picture was taken.

use crate::studio_menu::require_project_window;
use feedbax_studio::contracts::{
    CaptureRefused, CaptureRefusedCode, CaptureRegion, PICTURE_MAX_BYTES, PICTURE_MAX_PIXELS,
};
use tauri::{ipc::Response, WebviewWindow};

/// A region of the webview in its own points, and the width in points WebKit draws it at.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shot {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    drawn_width: f64,
}

/// The part of `rect` inside a viewport of `viewport` CSS pixels, in the webview's points at `zoom`, drawn small
/// enough that at `scale` pixels per point it has at most `PICTURE_MAX_PIXELS`. Nothing when no part has an area.
fn shot(rect: &CaptureRegion, viewport: (f64, f64), zoom: f64, scale: f64) -> Option<Shot> {
    let left = rect.x.max(0.0);
    let top = rect.y.max(0.0);
    let right = (rect.x + rect.width).min(viewport.0);
    let bottom = (rect.y + rect.height).min(viewport.1);
    if !(right - left >= 1.0 && bottom - top >= 1.0) {
        return None;
    }
    let (width, height) = ((right - left) * zoom, (bottom - top) * zoom);
    let pixels = (width * scale).ceil() * (height * scale).ceil();
    let shrink = (PICTURE_MAX_PIXELS as f64 / pixels).sqrt().min(1.0);
    let drawn_width = if shrink < 1.0 {
        // Whole pixels on both sides, rounded down so that WebKit's rounding up of the height stays within the limit.
        ((width * scale * shrink).floor() - 1.0) / scale
    } else {
        width
    };
    Some(Shot {
        x: left * zoom,
        y: top * zoom,
        width,
        height,
        drawn_width,
    })
}

fn refused(code: CaptureRefusedCode) -> CaptureRefused {
    CaptureRefused { code }
}

fn failed(reason: impl std::fmt::Display) -> CaptureRefused {
    eprintln!("Studio could not take a picture of a window: {reason}");
    refused(CaptureRefusedCode::CaptureFailed)
}

/// A PNG of `rect` of a project window's viewport, or why there is none.
#[tauri::command]
pub async fn capture_studio_region(
    window: WebviewWindow,
    rect: CaptureRegion,
) -> Result<Response, CaptureRefused> {
    require_project_window(&window).map_err(failed)?;
    let bytes = platform::capture(&window, rect).await?;
    if bytes.len() as u64 > PICTURE_MAX_BYTES {
        return Err(refused(CaptureRefusedCode::PictureTooLarge));
    }
    Ok(Response::new(bytes))
}

#[cfg(target_os = "macos")]
mod platform {
    use super::{failed, refused, shot, CaptureRefused, CaptureRefusedCode, CaptureRegion, Shot};
    use block2::RcBlock;
    use objc2::{rc::Retained, runtime::AnyObject, AnyThread, MainThreadMarker, Message};
    use objc2_app_kit::{
        NSBitmapImageFileType, NSBitmapImageRep, NSImage, NSImageScaling, NSImageView, NSWindow,
        NSWindowOrderingMode,
    };
    use objc2_core_foundation::{CGPoint, CGRect, CGSize};
    use objc2_foundation::{NSDictionary, NSError, NSNumber, NSString};
    use objc2_web_kit::{WKContentWorld, WKSnapshotConfiguration, WKWebView};
    use std::{
        cell::RefCell,
        collections::BTreeMap,
        sync::{
            atomic::{AtomicU64, Ordering},
            mpsc,
        },
    };
    use tauri::WebviewWindow;

    thread_local! {
        static COVERS: RefCell<BTreeMap<u64, Retained<NSImageView>>> = const { RefCell::new(BTreeMap::new()) };
    }
    static NEXT_COVER: AtomicU64 = AtomicU64::new(0);

    const HIDE: &str = "const state = window.__windowShellCapture ??= {depth: 0, hidden: []};\
        if (state.depth++ === 0) state.hidden = [...document.querySelectorAll('[data-window-shell-capture=\"exclude\"]')]\
          .map(element => {\
            const saved = [element, element.style.getPropertyValue('opacity'), element.style.getPropertyPriority('opacity')];\
            element.style.setProperty('opacity', '0', 'important');\
            return saved;\
          });";
    const RESTORE: &str = "const state = window.__windowShellCapture;\
        if (state && --state.depth === 0) {\
          for (const [element, value, priority] of state.hidden)\
            value ? element.style.setProperty('opacity', value, priority) : element.style.removeProperty('opacity');\
          state.hidden = [];\
        }";

    /// Runs `step` with the window's webview on the main thread and waits for what it sends.
    async fn on_webview<T: Send + 'static>(
        window: &WebviewWindow,
        step: impl FnOnce(&WKWebView, &NSWindow, MainThreadMarker, mpsc::Sender<T>) + Send + 'static,
    ) -> Result<T, CaptureRefused> {
        let (sender, receiver) = mpsc::channel();
        window
            .with_webview(move |platform| {
                let main = MainThreadMarker::new().expect("Wry runs with_webview on the main thread");
                let webview = unsafe { &*platform.inner().cast::<WKWebView>() };
                let native = unsafe { &*platform.ns_window().cast::<NSWindow>() };
                step(webview, native, main, sender);
            })
            .map_err(failed)?;
        tauri::async_runtime::spawn_blocking(move || receiver.recv())
            .await
            .map_err(failed)?
            .map_err(|_| failed("the window closed while its picture was taken"))
    }

    fn snapshot(
        webview: &WKWebView,
        main: MainThreadMarker,
        rect: Option<CGRect>,
        drawn_width: Option<f64>,
        after_screen_updates: bool,
        done: impl Fn(Result<&NSImage, String>) + 'static,
    ) {
        let configuration = unsafe { WKSnapshotConfiguration::new(main) };
        unsafe {
            if let Some(rect) = rect {
                configuration.setRect(rect);
            }
            if let Some(width) = drawn_width {
                configuration.setSnapshotWidth(Some(&NSNumber::new_f64(width)));
            }
            configuration.setAfterScreenUpdates(after_screen_updates);
        }
        let completion = RcBlock::new(move |image: *mut NSImage, error: *mut NSError| {
            done(match (unsafe { image.as_ref() }, unsafe { error.as_ref() }) {
                (Some(image), _) => Ok(image),
                (None, Some(error)) => Err(error.localizedDescription().to_string()),
                (None, None) => Err("WebKit gave no picture".into()),
            })
        });
        unsafe { webview.takeSnapshotWithConfiguration_completionHandler(Some(&configuration), &completion) };
    }

    fn script(webview: &WKWebView, main: MainThreadMarker, source: &str, done: impl Fn(Result<(), String>) + 'static) {
        let completion = RcBlock::new(move |_: *mut AnyObject, error: *mut NSError| {
            done(match unsafe { error.as_ref() } {
                Some(error) => Err(error.localizedDescription().to_string()),
                None => Ok(()),
            })
        });
        unsafe {
            webview.callAsyncJavaScript_arguments_inFrame_inContentWorld_completionHandler(
                &NSString::from_str(source),
                None,
                None,
                &WKContentWorld::pageWorld(main),
                Some(&completion),
            );
        }
    }

    fn png(image: &NSImage) -> Result<Vec<u8>, String> {
        let cg = unsafe { image.CGImageForProposedRect_context_hints(std::ptr::null_mut(), None, None) }
            .ok_or("the picture has no bitmap")?;
        let bitmap = NSBitmapImageRep::initWithCGImage(NSBitmapImageRep::alloc(), &cg);
        let data = unsafe {
            bitmap.representationUsingType_properties(NSBitmapImageFileType::PNG, &NSDictionary::new())
        }
        .ok_or("the picture could not be encoded")?;
        Ok(data.to_vec())
    }

    /// Plans the shot from the webview's size, and lays a frozen picture of the webview over it as it is drawn now.
    async fn cover(window: &WebviewWindow, rect: CaptureRegion, id: u64) -> Result<Shot, CaptureRefused> {
        on_webview(window, move |webview, native, main, sender| {
            let zoom = unsafe { webview.pageZoom() };
            let bounds = webview.bounds();
            let viewport = (bounds.size.width / zoom, bounds.size.height / zoom);
            let Some(planned) = shot(&rect, viewport, zoom, native.backingScaleFactor()) else {
                let _ = sender.send(Err(refused(CaptureRefusedCode::RegionNotVisible)));
                return;
            };
            let frame = webview.frame();
            let below = webview.retain();
            snapshot(webview, main, None, None, false, move |image| {
                let image = match image {
                    Ok(image) => image,
                    Err(reason) => return drop(sender.send(Err(failed(reason)))),
                };
                let Some(superview) = (unsafe { below.superview() }) else {
                    return drop(sender.send(Err(failed("the webview is not in a window"))));
                };
                let view = NSImageView::imageViewWithImage(image, main);
                view.setFrame(frame);
                view.setImageScaling(NSImageScaling::ScaleAxesIndependently);
                superview.addSubview_positioned_relativeTo(&view, NSWindowOrderingMode::Above, Some(&below));
                COVERS.with_borrow_mut(|covers| covers.insert(id, view));
                let _ = sender.send(Ok(planned));
            });
        })
        .await?
    }

    async fn picture(window: &WebviewWindow, planned: Shot) -> Result<Vec<u8>, CaptureRefused> {
        on_webview(window, |webview, _, main, sender| {
            script(webview, main, HIDE, move |hidden| drop(sender.send(hidden)))
        })
        .await?
        .map_err(failed)?;
        on_webview(window, move |webview, _, main, sender| {
            let rect = CGRect::new(
                CGPoint::new(planned.x, planned.y),
                CGSize::new(planned.width, planned.height),
            );
            snapshot(webview, main, Some(rect), Some(planned.drawn_width), true, move |image| {
                let _ = sender.send(image.and_then(png));
            })
        })
        .await?
        .map_err(failed)
    }

    /// Shows the excluded elements again, waits until WebKit has drawn them, and removes the cover.
    async fn uncover(window: &WebviewWindow, id: u64) -> Result<(), CaptureRefused> {
        on_webview(window, move |webview, _, main, sender| {
            let shown = webview.retain();
            script(webview, main, RESTORE, move |restored| {
                if let Err(reason) = restored {
                    eprintln!("Studio could not show the notes layer again after a picture: {reason}");
                }
                let sender = sender.clone();
                let pixel = CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(1.0, 1.0));
                snapshot(&shown, main, Some(pixel), None, true, move |_| {
                    if let Some(view) = COVERS.with_borrow_mut(|covers| covers.remove(&id)) {
                        view.removeFromSuperview();
                    }
                    let _ = sender.send(());
                });
            })
        })
        .await
    }

    pub async fn capture(window: &WebviewWindow, rect: CaptureRegion) -> Result<Vec<u8>, CaptureRefused> {
        let id = NEXT_COVER.fetch_add(1, Ordering::Relaxed);
        let planned = cover(window, rect, id).await?;
        let taken = picture(window, planned).await;
        uncover(window, id).await?;
        taken
    }
}

#[cfg(not(target_os = "macos"))]
mod platform {
    use super::{failed, CaptureRefused, CaptureRegion};
    use tauri::WebviewWindow;

    pub async fn capture(_window: &WebviewWindow, _rect: CaptureRegion) -> Result<Vec<u8>, CaptureRefused> {
        Err(failed("a picture of a window requires macOS"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(x: f64, y: f64, width: f64, height: f64) -> CaptureRegion {
        CaptureRegion { x, y, width, height }
    }

    #[test]
    fn a_region_partly_outside_the_viewport_gives_its_visible_part() {
        let planned = shot(&region(-50.0, 700.0, 200.0, 300.0), (1200.0, 800.0), 1.0, 2.0).unwrap();
        assert_eq!((planned.x, planned.y, planned.width, planned.height), (0.0, 700.0, 150.0, 100.0));
        assert_eq!(planned.drawn_width, 150.0);
        let zoomed = shot(&region(10.0, 20.0, 100.0, 50.0), (1200.0, 800.0), 1.25, 2.0).unwrap();
        assert_eq!((zoomed.x, zoomed.y, zoomed.width, zoomed.height), (12.5, 25.0, 125.0, 62.5));
    }

    #[test]
    fn a_region_outside_the_viewport_or_without_area_gives_none() {
        for rect in [
            region(1300.0, 10.0, 100.0, 100.0),
            region(10.0, -200.0, 100.0, 100.0),
            region(10.0, 10.0, 0.0, 100.0),
            region(10.0, 10.0, 100.0, 0.0),
        ] {
            assert_eq!(shot(&rect, (1200.0, 800.0), 1.0, 2.0), None, "{rect:?}");
        }
    }

    #[test]
    fn a_whole_window_on_a_dense_display_is_within_the_picture_limit() {
        for (width, height, scale) in [(2560.0, 1600.0, 2.0), (3008.0, 1692.0, 2.0), (1200.0, 9000.0, 3.0)] {
            let planned = shot(&region(0.0, 0.0, width, height), (width, height), 1.0, scale).unwrap();
            let pixel_width = (planned.drawn_width * scale).round();
            let pixel_height = (pixel_width * planned.height / planned.width).ceil();
            assert!(pixel_width * pixel_height <= PICTURE_MAX_PIXELS as f64, "{width}x{height}@{scale}");
            assert!(pixel_width * pixel_height > 0.9 * PICTURE_MAX_PIXELS as f64, "{width}x{height}@{scale}");
        }
    }
}
