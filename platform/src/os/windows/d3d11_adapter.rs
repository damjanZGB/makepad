//! Which GPU adapter the D3D11 device is created on, and moving it to another one.
//!
//! By default the device is made on `EnumAdapters(0)`: whatever adapter Windows lists first FOR
//! THIS PROCESS. On a hybrid-graphics laptop that order is per application (Windows' graphics
//! preference, the vendor's Optimus/Switchable profiles), so two programs on one machine can each
//! get a different "first" adapter. That is harmless for drawing, but a shared texture can only be
//! opened on the adapter that created it (Microsoft: "You cannot open a shared resource on an
//! adapter other than the adapter on which the resource was created",
//! `IDXGIFactory2::GetSharedResourceAdapterLuid`). An application that hands textures to another
//! process therefore needs to put its device on THAT process's adapter.
//!
//! [`Cx::request_d3d11_adapter`] records the adapter wanted (by LUID, the per-boot adapter id
//! `IDXGIFactory4::EnumAdapterByLuid` takes) and, when the device is on a different one, rebuilds
//! the device through the device-loss recovery in `windows.rs` (`recover_lost_d3d11_device`), which
//! already recreates every GPU resource and swap chain. `create_device_tier` asks [`pick_adapter`]
//! for the adapter every time it builds a device, so the choice also survives a later real device
//! loss.

use crate::{
    cx::Cx,
    windows::{
        core::Interface,
        Win32::{
            Foundation::LUID,
            Graphics::{
                Direct3D11::ID3D11Device,
                Dxgi::{
                    CreateDXGIFactory2, IDXGIAdapter, IDXGIDevice, IDXGIFactory2, IDXGIFactory4,
                    DXGI_CREATE_FACTORY_FLAGS,
                },
            },
        },
    },
};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Mutex,
};

/// The adapter a device was created on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct D3d11AdapterInfo {
    /// The adapter LUID packed as `HighPart << 32 | LowPart`. Valid until the next reboot (or
    /// driver reinstall); never persist it.
    pub luid: u64,
    /// `DXGI_ADAPTER_DESC::Description`, e.g. "NVIDIA GeForce RTX 2050".
    pub name: String,
    /// Counts device creations in this process (1 = the first device). It changes whenever the
    /// device is rebuilt, on the same adapter or another, which is when a texture shared with
    /// another process has to be re-offered.
    pub device_generation: u64,
}

/// What [`Cx::request_d3d11_adapter`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum D3d11AdapterRequest {
    /// The device is already on that adapter; nothing changes.
    AlreadyOn,
    /// The device is being rebuilt on that adapter. [`Cx::d3d11_adapter`] reports the new one
    /// once the rebuild has run (on the next turn of the event loop).
    Switching,
    /// No adapter with that LUID exists in this process's enumeration; nothing changes.
    NotFound,
}

/// `0` = no preference: use `EnumAdapters(0)`. A LUID of all zeroes is never a real adapter.
static PREFERRED: AtomicU64 = AtomicU64::new(0);
static CURRENT: Mutex<Option<D3d11AdapterInfo>> = Mutex::new(None);
static DEVICE_GENERATION: AtomicU64 = AtomicU64::new(0);

pub fn luid_to_u64(luid: LUID) -> u64 {
    ((luid.HighPart as u32 as u64) << 32) | luid.LowPart as u64
}

pub fn u64_to_luid(v: u64) -> LUID {
    LUID {
        LowPart: v as u32,
        HighPart: (v >> 32) as u32 as i32,
    }
}

/// The adapter the current device was created on; `None` before the first device exists.
pub fn current_d3d11_adapter() -> Option<D3d11AdapterInfo> {
    CURRENT.lock().ok().and_then(|c| c.clone())
}

fn describe(adapter: &IDXGIAdapter, device_generation: u64) -> Option<D3d11AdapterInfo> {
    let desc = unsafe { adapter.GetDesc() }.ok()?;
    let len = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    Some(D3d11AdapterInfo {
        luid: luid_to_u64(desc.AdapterLuid),
        name: String::from_utf16_lossy(&desc.Description[..len]),
        device_generation,
    })
}

/// The adapter `device` lives on, asked of the device itself.
pub(crate) fn adapter_of(device: &ID3D11Device) -> Option<IDXGIAdapter> {
    let dxgi: IDXGIDevice = device.cast().ok()?;
    unsafe { dxgi.GetAdapter() }.ok()
}

/// The adapter the next device should be created on: the preferred one when it is still
/// enumerable, otherwise `EnumAdapters(0)`. The second element says whether the preference was
/// honoured, so a failed creation on it can fall back without looping.
pub(crate) fn pick_adapter(
    factory: &IDXGIFactory2,
) -> windows_core::Result<(IDXGIAdapter, bool)> {
    let wanted = PREFERRED.load(Ordering::Relaxed);
    if wanted != 0 {
        let by_luid = factory
            .cast::<IDXGIFactory4>()
            .and_then(|f4| unsafe { f4.EnumAdapterByLuid::<IDXGIAdapter>(u64_to_luid(wanted)) });
        match by_luid {
            Ok(adapter) => return Ok((adapter, true)),
            Err(e) => crate::error!(
                "D3D11: the requested adapter {:016x} is not available ({}); using the default one",
                wanted,
                e
            ),
        }
    }
    Ok((unsafe { factory.EnumAdapters(0) }?, false))
}

/// A creation on the preferred adapter failed: drop the preference so the retry (and every later
/// rebuild) uses the default adapter instead of failing the same way forever.
pub(crate) fn preferred_adapter_failed(err: &windows_core::Error) {
    let wanted = PREFERRED.swap(0, Ordering::Relaxed);
    crate::error!(
        "D3D11: could not create a device on the requested adapter {:016x} ({}); using the default one",
        wanted,
        err
    );
}

/// Record (and log) the adapter a freshly created device is on.
pub(crate) fn device_created_on(adapter: &IDXGIAdapter) {
    let generation = DEVICE_GENERATION.fetch_add(1, Ordering::Relaxed) + 1;
    let info = describe(adapter, generation);
    if let Some(info) = &info {
        crate::log!(
            "D3D11 device created on adapter '{}' (luid {:016x})",
            info.name,
            info.luid
        );
    }
    if let Ok(mut current) = CURRENT.lock() {
        *current = info;
    }
}

fn adapter_exists(luid: u64) -> bool {
    let Ok(factory) = (unsafe { CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) })
    else {
        return false;
    };
    unsafe { factory.EnumAdapterByLuid::<IDXGIAdapter>(u64_to_luid(luid)) }.is_ok()
}

impl Cx {
    /// The adapter the D3D11 device is on right now.
    pub fn d3d11_adapter(&self) -> Option<D3d11AdapterInfo> {
        current_d3d11_adapter()
    }

    /// Put the D3D11 device on the adapter with this LUID (see [`D3d11AdapterInfo::luid`]).
    ///
    /// Call it from the UI thread. When a switch is needed, the device and everything made from it
    /// are rebuilt on the next turn of the event loop, exactly as after a device loss: windows keep
    /// their last frame for that moment and every texture is recreated, so a texture shared with
    /// another process gets a NEW shared resource and must be re-offered by the application.
    pub fn request_d3d11_adapter(&mut self, luid: u64) -> D3d11AdapterRequest {
        if luid == 0 {
            return D3d11AdapterRequest::NotFound;
        }
        if current_d3d11_adapter().is_some_and(|c| c.luid == luid) {
            PREFERRED.store(luid, Ordering::Relaxed);
            return D3d11AdapterRequest::AlreadyOn;
        }
        if !adapter_exists(luid) {
            return D3d11AdapterRequest::NotFound;
        }
        PREFERRED.store(luid, Ordering::Relaxed);
        self.os.d3d11_force_recreate = true;
        self.os.d3d11_adapter_switch = true;
        crate::log!("D3D11: moving the device to adapter {:016x}", luid);
        D3d11AdapterRequest::Switching
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_luid_round_trips_through_its_packed_form() {
        let luid = LUID {
            LowPart: 0x0000_D1B5,
            HighPart: 0x0000_0001,
        };
        let packed = luid_to_u64(luid);
        assert_eq!(packed, 0x0000_0001_0000_D1B5);
        let back = u64_to_luid(packed);
        assert_eq!((back.LowPart, back.HighPart), (luid.LowPart, luid.HighPart));
    }

    #[test]
    fn a_negative_high_part_keeps_its_bits() {
        let luid = LUID {
            LowPart: 0xFFFF_FFFF,
            HighPart: -1,
        };
        let back = u64_to_luid(luid_to_u64(luid));
        assert_eq!((back.LowPart, back.HighPart), (0xFFFF_FFFF, -1));
    }
}
