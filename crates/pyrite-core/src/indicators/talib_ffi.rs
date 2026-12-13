//! Runtime `dlopen` FFI reflection wrapper exposing all 158 native C TA-Lib indicators causally.
//!
//! # Plain-English Role
//! Technical researchers expect the full industry-standard C TA-Lib suite (Bollinger Bands, MACD,
//! Stochastic, ADX, Hilbert Transform cycles, 61 candlestick patterns, linear regression, and math
//! transforms) at native C speed, without forcing `cargo build` or CI machines without `ta-lib-devel`
//! installed to fail at link time. This module loads `libta_lib.so` (or `libta_lib.dylib`) dynamically
//! at runtime via `dlopen`, introspects TA-Lib's own `ta_abstract.h` metadata tables to auto-generate
//! parameter schemas and chart styles, and evaluates every function with strict causal index alignment.
//!
//! # Exact Mechanism
//! 1. **Zero-Link-Breakage Loading (`load_talib_api`)**: Uses `OnceLock` to probe `PYRITE_TALIB_PATH`
//!    and standard system library paths via `libc::dlopen(..., RTLD_NOW | RTLD_LOCAL)`, calls
//!    `TA_Initialize()`, and resolves 20 `TA_*` reflection/execution symbols with `dlsym`. If absent,
//!    `discover_talib_indicators` returns an empty `Vec` gracefully.
//! 2. **Abstract Metadata Reflection (`discover_talib_indicators` / `inspect_func`)**: Iterates all
//!    TA-Lib groups (`TA_GroupTableAlloc`) and function tables (`TA_FuncTableAlloc`), reading
//!    `TA_FuncInfo`, input specs, optional parameter ranges/lists (clamping TA-Lib's `+/- 100_000`
//!    sentinel limits to ergonomic UI slider bounds while preserving legal C ranges), and output flags
//!    (`TA_FUNC_FLG_OVERLAP` -> `PriceOverlay`, `TA_OUT_HISTO` / `TA_OUT_PATTERN_*` -> `Histogram`).
//! 3. **Zero-Lookahead Execution (`TaLibIndicator::compute`)**: Allocates an RAII-freed `TA_ParamHolder`
//!    (`ParamHolderGuard`), binds optional parameters, checks `TA_GetLookback`, wires contiguous OHLCV
//!    buffers, invokes `TA_CallFunc(holder, 0, n - 1, &mut out_beg_idx, &mut out_nb_elem)`, and places
//!    each C output sample `k` at bar index `out_beg_idx + k` while leaving `[0..out_beg_idx]` as `None`.

use crate::indicators::{
    param_f64, param_i64, Indicator, IndicatorOutput, IndicatorPlacement, IndicatorPoint,
    IndicatorSeries, ParamSchema, ParamType, SeriesStyle,
};
use crate::vault::OhlcvBar;
use anyhow::{anyhow, Result};
use libc::{c_char, c_double, c_int, c_uint, c_void};
use serde_json::{json, Value};
use std::ffi::{CStr, CString};
use std::sync::{Arc, OnceLock};

/// TA-Lib `TA_RetCode` status indicating success (`0`).
const TA_SUCCESS: c_int = 0;

/// `TA_FuncFlags` bit (`0x01000000`) marking indicators whose outputs share the price scale (`PriceOverlay`).
const TA_FUNC_FLG_OVERLAP: c_int = 0x0100_0000;

/// `TA_InputParameterType` enum discriminant for multi-array OHLCV price inputs (`inPriceOHLCV`).
const TA_INPUT_PRICE: c_int = 0;
/// `TA_InputParameterType` enum discriminant for a single `f64` series input (`inReal`).
const TA_INPUT_REAL: c_int = 1;
/// `TA_InputParameterType` enum discriminant for an `i32` series input (`inInteger`).
const TA_INPUT_INTEGER: c_int = 2;

/// `TA_OptInputParameterType` discriminant for a continuous `[min, max]` floating-point option.
const TA_OPTIN_REAL_RANGE: c_int = 0;
/// `TA_OptInputParameterType` discriminant for a discrete enumerated floating-point option list.
const TA_OPTIN_REAL_LIST: c_int = 1;
/// `TA_OptInputParameterType` discriminant for a continuous `[min, max]` integer option (e.g. `optInTimePeriod`).
const TA_OPTIN_INTEGER_RANGE: c_int = 2;
/// `TA_OptInputParameterType` discriminant for an enumerated integer option list (e.g. `optInMAType`).
const TA_OPTIN_INTEGER_LIST: c_int = 3;

/// `TA_OutputParameterType` discriminant for `double*` output buffers (`outReal*`).
const TA_OUTPUT_REAL: c_int = 0;
/// `TA_OutputParameterType` discriminant for `int*` output buffers (`outInteger*`, e.g. `CDL*` patterns).
const TA_OUTPUT_INTEGER: c_int = 1;

/// `TA_OutputFlags` bit requesting a dotted line trace.
const TA_OUT_DOT_LINE: c_int = 0x0000_0002;
/// `TA_OutputFlags` bit requesting a dashed line trace (e.g. Bollinger upper/lower bands).
const TA_OUT_DASH_LINE: c_int = 0x0000_0004;
/// `TA_OutputFlags` bit requesting a histogram trace (e.g. `outMACDHist`).
const TA_OUT_HISTO: c_int = 0x0000_0010;
/// `TA_OutputFlags` bit marking boolean candlestick pattern detections.
const TA_OUT_PATTERN_BOOL: c_int = 0x0000_0020;
/// `TA_OutputFlags` bit marking bullish (`+100`) / bearish (`-100`) candlestick pattern outputs.
const TA_OUT_PATTERN_BULL_BEAR: c_int = 0x0000_0040;
/// `TA_OutputFlags` bit marking candlestick pattern strength outputs (`+/-100`, `+/-200`).
const TA_OUT_PATTERN_STRENGTH: c_int = 0x0000_0080;

/// Default multi-series stroke color cycle for multi-output TA-Lib indicators.
const SERIES_PALETTE: &[&str] = &[
    "#38bdf8", "#f59e0b", "#a78bfa", "#22c55e", "#f43f5e", "#06b6d4",
];

/// C ABI mirror of `TA_StringTable` returned by `TA_GroupTableAlloc` and `TA_FuncTableAlloc`.
#[repr(C)]
struct TaStringTable {
    size: c_uint,
    string: *const *const c_char,
    hidden_data: *mut c_void,
}

/// C ABI mirror of `TA_FuncInfo` from `ta_abstract.h`.
#[repr(C)]
struct TaFuncInfo {
    name: *const c_char,
    group: *const c_char,
    hint: *const c_char,
    camel_case_name: *const c_char,
    flags: c_int,
    nb_input: c_uint,
    nb_opt_input: c_uint,
    nb_output: c_uint,
    handle: *const c_void,
}

/// C ABI mirror of `TA_RealRange` describing min/max/precision bounds for `TA_OPTIN_REAL_RANGE`.
#[repr(C)]
struct TaRealRange {
    min: c_double,
    max: c_double,
    precision: c_int,
    suggested_start: c_double,
    suggested_end: c_double,
    suggested_increment: c_double,
}

/// C ABI mirror of `TA_IntegerRange` describing min/max bounds for `TA_OPTIN_INTEGER_RANGE`.
#[repr(C)]
struct TaIntegerRange {
    min: c_int,
    max: c_int,
    suggested_start: c_int,
    suggested_end: c_int,
    suggested_increment: c_int,
}

/// C ABI mirror of `TA_RealDataPair` inside a `TA_RealList`.
#[repr(C)]
struct TaRealDataPair {
    value: c_double,
    string: *const c_char,
}

/// C ABI mirror of `TA_IntegerDataPair` inside a `TA_IntegerList` (such as `TA_MAType` enum names).
#[repr(C)]
struct TaIntegerDataPair {
    value: c_int,
    string: *const c_char,
}

/// C ABI mirror of `TA_RealList` for discrete float options.
#[repr(C)]
struct TaRealList {
    data: *const TaRealDataPair,
    nb_element: c_uint,
}

/// C ABI mirror of `TA_IntegerList` for discrete integer options.
#[repr(C)]
struct TaIntegerList {
    data: *const TaIntegerDataPair,
    nb_element: c_uint,
}

/// C ABI mirror of `TA_InputParameterInfo` describing a required data array slot.
#[repr(C)]
struct TaInputParameterInfo {
    param_type: c_int,
    param_name: *const c_char,
    flags: c_int,
}

/// C ABI mirror of `TA_OptInputParameterInfo` describing a tunable optional parameter.
#[repr(C)]
struct TaOptInputParameterInfo {
    param_type: c_int,
    param_name: *const c_char,
    flags: c_int,
    display_name: *const c_char,
    data_set: *const c_void,
    default_value: c_double,
    hint: *const c_char,
    help_file: *const c_char,
}

/// C ABI mirror of `TA_OutputParameterInfo` describing an output array slot and its plot flags.
#[repr(C)]
struct TaOutputParameterInfo {
    param_type: c_int,
    param_name: *const c_char,
    flags: c_int,
}

type FnInitialize = unsafe extern "C" fn() -> c_int;
type FnGroupTableAlloc = unsafe extern "C" fn(*mut *mut TaStringTable) -> c_int;
type FnGroupTableFree = unsafe extern "C" fn(*mut TaStringTable) -> c_int;
type FnFuncTableAlloc = unsafe extern "C" fn(*const c_char, *mut *mut TaStringTable) -> c_int;
type FnFuncTableFree = unsafe extern "C" fn(*mut TaStringTable) -> c_int;
type FnGetFuncHandle = unsafe extern "C" fn(*const c_char, *mut *const c_void) -> c_int;
type FnGetFuncInfo = unsafe extern "C" fn(*const c_void, *mut *const TaFuncInfo) -> c_int;
type FnGetInputInfo =
    unsafe extern "C" fn(*const c_void, c_uint, *mut *const TaInputParameterInfo) -> c_int;
type FnGetOptInputInfo =
    unsafe extern "C" fn(*const c_void, c_uint, *mut *const TaOptInputParameterInfo) -> c_int;
type FnGetOutputInfo =
    unsafe extern "C" fn(*const c_void, c_uint, *mut *const TaOutputParameterInfo) -> c_int;
type FnParamHolderAlloc = unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> c_int;
type FnParamHolderFree = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnSetInputIntegerPtr = unsafe extern "C" fn(*mut c_void, c_uint, *const c_int) -> c_int;
type FnSetInputRealPtr = unsafe extern "C" fn(*mut c_void, c_uint, *const c_double) -> c_int;
type FnSetInputPricePtr = unsafe extern "C" fn(
    *mut c_void,
    c_uint,
    *const c_double,
    *const c_double,
    *const c_double,
    *const c_double,
    *const c_double,
    *const c_double,
) -> c_int;
type FnSetOptInputInteger = unsafe extern "C" fn(*mut c_void, c_uint, c_int) -> c_int;
type FnSetOptInputReal = unsafe extern "C" fn(*mut c_void, c_uint, c_double) -> c_int;
type FnSetOutputIntegerPtr = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_int) -> c_int;
type FnSetOutputRealPtr = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_double) -> c_int;
type FnGetLookback = unsafe extern "C" fn(*const c_void, *mut c_int) -> c_int;
type FnCallFunc =
    unsafe extern "C" fn(*const c_void, c_int, c_int, *mut c_int, *mut c_int) -> c_int;

/// Process-lifetime vtable of dynamically resolved C TA-Lib abstract interface function pointers.
struct TaLibApi {
    _lib_handle: *mut c_void,
    group_table_alloc: FnGroupTableAlloc,
    group_table_free: FnGroupTableFree,
    func_table_alloc: FnFuncTableAlloc,
    func_table_free: FnFuncTableFree,
    get_func_handle: FnGetFuncHandle,
    get_func_info: FnGetFuncInfo,
    get_input_info: FnGetInputInfo,
    get_opt_input_info: FnGetOptInputInfo,
    get_output_info: FnGetOutputInfo,
    param_holder_alloc: FnParamHolderAlloc,
    param_holder_free: FnParamHolderFree,
    set_input_integer_ptr: FnSetInputIntegerPtr,
    set_input_real_ptr: FnSetInputRealPtr,
    set_input_price_ptr: FnSetInputPricePtr,
    set_opt_input_integer: FnSetOptInputInteger,
    set_opt_input_real: FnSetOptInputReal,
    set_output_integer_ptr: FnSetOutputIntegerPtr,
    set_output_real_ptr: FnSetOutputRealPtr,
    get_lookback: FnGetLookback,
    call_func: FnCallFunc,
}

// Function pointers and dlopen library handle live for the entire process lifetime.
unsafe impl Send for TaLibApi {}
unsafe impl Sync for TaLibApi {}

/// Singleton slot caching the dynamically opened C TA-Lib vtable (or `None` when not installed).
static TALIB_API: OnceLock<Option<TaLibApi>> = OnceLock::new();

/// Look up a named C symbol inside `lib` via `libc::dlsym` and reinterpret it as function pointer `T`.
unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let ptr = libc::dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        return None;
    }
    Some(std::mem::transmute_copy(&ptr))
}

/// Attempt once per process to `dlopen` `libta_lib`, run `TA_Initialize()`, and populate `TaLibApi`.
fn load_talib_api() -> Option<&'static TaLibApi> {
    TALIB_API
        .get_or_init(|| unsafe {
            let mut candidates: Vec<String> = Vec::new();
            if let Ok(env_path) = std::env::var("PYRITE_TALIB_PATH") {
                if !env_path.trim().is_empty() {
                    candidates.push(env_path);
                }
            }
            for p in [
                "libta_lib.so.0",
                "libta_lib.so",
                "/lib64/libta_lib.so.0",
                "/lib/libta_lib.so.0",
                "/usr/lib64/libta_lib.so.0",
                "/usr/lib/libta_lib.so.0",
                "/usr/local/lib/libta_lib.so.0",
                "libta-lib.so.0",
                "libta-lib.so",
                "libta_lib.dylib",
                "/opt/homebrew/lib/libta_lib.dylib",
            ] {
                candidates.push(p.to_string());
            }

            let mut lib: *mut c_void = std::ptr::null_mut();
            for cand in &candidates {
                if let Ok(c_path) = CString::new(cand.as_str()) {
                    let h = libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                    if !h.is_null() {
                        lib = h;
                        break;
                    }
                }
            }
            if lib.is_null() {
                return None;
            }

            let initialize: FnInitialize = load_sym(lib, "TA_Initialize")?;
            if initialize() != TA_SUCCESS {
                libc::dlclose(lib);
                return None;
            }

            let api = TaLibApi {
                _lib_handle: lib,
                group_table_alloc: load_sym(lib, "TA_GroupTableAlloc")?,
                group_table_free: load_sym(lib, "TA_GroupTableFree")?,
                func_table_alloc: load_sym(lib, "TA_FuncTableAlloc")?,
                func_table_free: load_sym(lib, "TA_FuncTableFree")?,
                get_func_handle: load_sym(lib, "TA_GetFuncHandle")?,
                get_func_info: load_sym(lib, "TA_GetFuncInfo")?,
                get_input_info: load_sym(lib, "TA_GetInputParameterInfo")?,
                get_opt_input_info: load_sym(lib, "TA_GetOptInputParameterInfo")?,
                get_output_info: load_sym(lib, "TA_GetOutputParameterInfo")?,
                param_holder_alloc: load_sym(lib, "TA_ParamHolderAlloc")?,
                param_holder_free: load_sym(lib, "TA_ParamHolderFree")?,
                set_input_integer_ptr: load_sym(lib, "TA_SetInputParamIntegerPtr")?,
                set_input_real_ptr: load_sym(lib, "TA_SetInputParamRealPtr")?,
                set_input_price_ptr: load_sym(lib, "TA_SetInputParamPricePtr")?,
                set_opt_input_integer: load_sym(lib, "TA_SetOptInputParamInteger")?,
                set_opt_input_real: load_sym(lib, "TA_SetOptInputParamReal")?,
                set_output_integer_ptr: load_sym(lib, "TA_SetOutputParamIntegerPtr")?,
                set_output_real_ptr: load_sym(lib, "TA_SetOutputParamRealPtr")?,
                get_lookback: load_sym(lib, "TA_GetLookback")?,
                call_func: load_sym(lib, "TA_CallFunc")?,
            };
            Some(api)
        })
        .as_ref()
}

/// RAII drop guard ensuring `TA_ParamHolderFree` always releases C heap memory on early return or error.
struct ParamHolderGuard {
    api: &'static TaLibApi,
    ptr: *mut c_void,
}

impl Drop for ParamHolderGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                (self.api.param_holder_free)(self.ptr);
            }
        }
    }
}

/// Convert a nullable NUL-terminated C string pointer into an owned UTF-8 `String` (empty if null).
unsafe fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    CStr::from_ptr(ptr).to_string_lossy().into_owned()
}

/// Reflected metadata for a required TA-Lib input array slot (`inPriceOHLCV`, `inReal*`, `inPeriods`).
#[derive(Debug, Clone)]
struct TaInputSpec {
    index: c_uint,
    param_type: c_int,
    param_name: String,
}

/// Reflected C legal domain and default value for an optional TA-Lib parameter.
#[derive(Debug, Clone)]
enum TaOptSpecKind {
    Integer {
        default: i64,
        legal_min: i64,
        legal_max: i64,
    },
    Real {
        default: f64,
        legal_min: f64,
        legal_max: f64,
    },
}

/// Reflected optional TA-Lib input pairing its slot index, JSON key, UI `ParamSchema`, and C domain bounds.
#[derive(Debug, Clone)]
struct TaOptInputSpec {
    index: c_uint,
    key: String,
    schema: ParamSchema,
    kind: TaOptSpecKind,
}

/// Reflected TA-Lib output buffer slot (`outReal*` or `outInteger*`) and plot style flags.
#[derive(Debug, Clone)]
struct TaOutputSpec {
    index: c_uint,
    param_type: c_int,
    param_name: String,
    flags: c_int,
}

/// Dynamically reflected native C TA-Lib indicator implementing Pyrite's `Indicator` trait.
pub struct TaLibIndicator {
    id: String,
    ta_name: String,
    ta_name_c: CString,
    display_name: String,
    category: String,
    description: String,
    placement: IndicatorPlacement,
    inputs: Vec<TaInputSpec>,
    real_input_count: usize,
    opt_inputs: Vec<TaOptInputSpec>,
    outputs: Vec<TaOutputSpec>,
    reference_lines: Vec<f64>,
}

/// Select standard horizontal sub-pane guide lines for well-known TA-Lib oscillators and candlestick patterns.
fn default_reference_lines(ta_name: &str, group: &str) -> Vec<f64> {
    if group == "Pattern Recognition" || ta_name.starts_with("CDL") {
        return vec![0.0];
    }
    match ta_name {
        "RSI" | "MFI" | "ULTOSC" => vec![30.0, 50.0, 70.0],
        "STOCH" | "STOCHF" | "STOCHRSI" => vec![20.0, 80.0],
        "WILLR" => vec![-80.0, -20.0],
        "CCI" => vec![-100.0, 0.0, 100.0],
        "MACD" | "MACDEXT" | "MACDFIX" | "PPO" | "APO" | "MOM" | "ROC" | "ROCP" | "ROCR100"
        | "CMO" | "BOP" | "TRIX" | "AROONOSC" | "ADOSC" => vec![0.0],
        "ADX" | "ADXR" => vec![20.0, 25.0],
        _ => Vec::new(),
    }
}

/// Strip TA-Lib's `"optIn"` prefix and lowercase the parameter name into a clean JSON key (e.g. `"optInTimePeriod"` -> `"timeperiod"`).
fn clean_param_key(raw: &str, idx: c_uint) -> String {
    let trimmed = raw
        .strip_prefix("optIn")
        .unwrap_or(raw)
        .trim()
        .to_lowercase();
    if trimmed.is_empty() {
        format!("param_{}", idx)
    } else {
        trimmed
    }
}

/// Strip TA-Lib's `"out"` prefix from output names, substituting the indicator name for generic `"outReal"` / `"outInteger"` slots.
fn clean_output_label(raw: &str, ta_name: &str, idx: usize) -> String {
    let stripped = raw
        .strip_prefix("out")
        .unwrap_or(raw)
        .trim();
    if stripped.is_empty() || stripped.eq_ignore_ascii_case("real") || stripped.eq_ignore_ascii_case("integer") {
        if idx == 0 {
            ta_name.to_string()
        } else {
            format!("{} #{}", ta_name, idx + 1)
        }
    } else {
        stripped.to_string()
    }
}

/// Reflect a single TA-Lib function by uppercase name (`ta_name`, e.g. `"BBANDS"`, `"MACD"`, `"CDLENGULFING"`) into a `TaLibIndicator`.
fn inspect_func(api: &'static TaLibApi, ta_name: &str) -> Option<TaLibIndicator> {
    let ta_name_c = CString::new(ta_name).ok()?;
    let mut handle: *const c_void = std::ptr::null();
    if unsafe { (api.get_func_handle)(ta_name_c.as_ptr(), &mut handle) } != TA_SUCCESS
        || handle.is_null()
    {
        return None;
    }

    let mut info_ptr: *const TaFuncInfo = std::ptr::null();
    if unsafe { (api.get_func_info)(handle, &mut info_ptr) } != TA_SUCCESS || info_ptr.is_null() {
        return None;
    }
    let info = unsafe { &*info_ptr };
    let group = unsafe { cstr_to_string(info.group) };
    let hint = unsafe { cstr_to_string(info.hint) };
    let placement = if (info.flags & TA_FUNC_FLG_OVERLAP) != 0 {
        IndicatorPlacement::PriceOverlay
    } else {
        IndicatorPlacement::SubPane
    };

    let mut inputs = Vec::with_capacity(info.nb_input as usize);
    let mut real_input_count = 0usize;
    for idx in 0..info.nb_input {
        let mut inp_ptr: *const TaInputParameterInfo = std::ptr::null();
        if unsafe { (api.get_input_info)(handle, idx, &mut inp_ptr) } != TA_SUCCESS
            || inp_ptr.is_null()
        {
            return None;
        }
        let inp = unsafe { &*inp_ptr };
        let pname = unsafe { cstr_to_string(inp.param_name) };
        if inp.param_type == TA_INPUT_REAL {
            real_input_count += 1;
        }
        inputs.push(TaInputSpec {
            index: idx,
            param_type: inp.param_type,
            param_name: pname,
        });
    }

    let mut opt_inputs = Vec::with_capacity(info.nb_opt_input as usize);
    for idx in 0..info.nb_opt_input {
        let mut opt_ptr: *const TaOptInputParameterInfo = std::ptr::null();
        if unsafe { (api.get_opt_input_info)(handle, idx, &mut opt_ptr) } != TA_SUCCESS
            || opt_ptr.is_null()
        {
            return None;
        }
        let opt = unsafe { &*opt_ptr };
        let raw_name = unsafe { cstr_to_string(opt.param_name) };
        let key = clean_param_key(&raw_name, idx);
        let disp = unsafe { cstr_to_string(opt.display_name) };
        let label = if disp.is_empty() { key.clone() } else { disp };
        let mut desc = unsafe { cstr_to_string(opt.hint) };

        match opt.param_type {
            TA_OPTIN_INTEGER_RANGE => {
                let (legal_min, legal_max) = if !opt.data_set.is_null() {
                    let r = unsafe { &*(opt.data_set as *const TaIntegerRange) };
                    (r.min as i64, r.max as i64)
                } else {
                    (1, 200)
                };
                let raw_def = if opt.default_value.is_finite() {
                    opt.default_value.round() as i64
                } else {
                    legal_min.max(1)
                };
                let def = raw_def.clamp(legal_min, legal_max);
                let ui_min = if legal_min <= -10_000 {
                    (-200_i64).min(def).max(legal_min)
                } else {
                    legal_min
                };
                let ui_max = if legal_max >= 10_000 {
                    (def.max(1) * 4).clamp(100, 300).max(def).min(legal_max)
                } else {
                    legal_max.max(ui_min)
                };
                let def_clamped = def.clamp(ui_min, ui_max);
                opt_inputs.push(TaOptInputSpec {
                    index: idx,
                    key: key.clone(),
                    schema: ParamSchema {
                        key,
                        label,
                        description: desc,
                        param_type: ParamType::Int {
                            min: ui_min,
                            max: ui_max,
                            step: 1,
                        },
                        default_value: json!(def_clamped),
                    },
                    kind: TaOptSpecKind::Integer {
                        default: def_clamped,
                        legal_min,
                        legal_max,
                    },
                });
            }
            TA_OPTIN_INTEGER_LIST => {
                let mut legal_min = 0i64;
                let mut legal_max = 8i64;
                if !opt.data_set.is_null() {
                    let list = unsafe { &*(opt.data_set as *const TaIntegerList) };
                    if !list.data.is_null() && list.nb_element > 0 {
                        let pairs = unsafe {
                            std::slice::from_raw_parts(list.data, list.nb_element as usize)
                        };
                        legal_min = pairs.iter().map(|p| p.value as i64).min().unwrap_or(0);
                        legal_max = pairs.iter().map(|p| p.value as i64).max().unwrap_or(8);
                        let legend: Vec<String> = pairs
                            .iter()
                            .map(|p| {
                                let s = unsafe { cstr_to_string(p.string) };
                                format!("{}={}", p.value, s)
                            })
                            .collect();
                        if !legend.is_empty() {
                            if !desc.is_empty() {
                                desc.push_str(" — ");
                            }
                            desc.push_str(&legend.join(", "));
                        }
                    }
                }
                let def = (opt.default_value.round() as i64).clamp(legal_min, legal_max);
                opt_inputs.push(TaOptInputSpec {
                    index: idx,
                    key: key.clone(),
                    schema: ParamSchema {
                        key,
                        label,
                        description: desc,
                        param_type: ParamType::Int {
                            min: legal_min,
                            max: legal_max,
                            step: 1,
                        },
                        default_value: json!(def),
                    },
                    kind: TaOptSpecKind::Integer {
                        default: def,
                        legal_min,
                        legal_max,
                    },
                });
            }
            TA_OPTIN_REAL_RANGE => {
                let (legal_min, legal_max, precision) = if !opt.data_set.is_null() {
                    let r = unsafe { &*(opt.data_set as *const TaRealRange) };
                    (r.min, r.max, r.precision)
                } else {
                    (-10.0, 10.0, 2)
                };
                let raw_def = if opt.default_value.is_finite() && opt.default_value > -1e30 {
                    opt.default_value
                } else {
                    0.0
                };
                let def = raw_def.clamp(legal_min, legal_max);
                let ui_min = if legal_min <= -1e6 {
                    (-10.0_f64).min(def - 5.0).max(legal_min)
                } else {
                    legal_min
                };
                let ui_max = if legal_max >= 1e6 {
                    if ui_min >= 0.0 {
                        (def.abs() * 4.0).max(10.0).min(legal_max)
                    } else {
                        10.0_f64.max(def + 5.0).min(legal_max)
                    }
                } else {
                    legal_max.max(ui_min)
                };
                let def_clamped = def.clamp(ui_min, ui_max);
                let span = (ui_max - ui_min).abs();
                let step = if span <= 1.0 {
                    0.01
                } else if precision >= 2 {
                    0.05
                } else if precision == 1 {
                    0.1
                } else {
                    0.25
                };
                opt_inputs.push(TaOptInputSpec {
                    index: idx,
                    key: key.clone(),
                    schema: ParamSchema {
                        key,
                        label,
                        description: desc,
                        param_type: ParamType::Float {
                            min: ui_min,
                            max: ui_max,
                            step,
                        },
                        default_value: json!(def_clamped),
                    },
                    kind: TaOptSpecKind::Real {
                        default: def_clamped,
                        legal_min,
                        legal_max,
                    },
                });
            }
            TA_OPTIN_REAL_LIST => {
                let mut legal_min = 0.0f64;
                let mut legal_max = 10.0f64;
                if !opt.data_set.is_null() {
                    let list = unsafe { &*(opt.data_set as *const TaRealList) };
                    if !list.data.is_null() && list.nb_element > 0 {
                        let pairs = unsafe {
                            std::slice::from_raw_parts(list.data, list.nb_element as usize)
                        };
                        legal_min = pairs
                            .iter()
                            .map(|p| p.value)
                            .fold(f64::INFINITY, f64::min);
                        legal_max = pairs
                            .iter()
                            .map(|p| p.value)
                            .fold(f64::NEG_INFINITY, f64::max);
                    }
                }
                let def = opt.default_value.clamp(legal_min, legal_max);
                opt_inputs.push(TaOptInputSpec {
                    index: idx,
                    key: key.clone(),
                    schema: ParamSchema {
                        key,
                        label,
                        description: desc,
                        param_type: ParamType::Float {
                            min: legal_min,
                            max: legal_max,
                            step: 0.1,
                        },
                        default_value: json!(def),
                    },
                    kind: TaOptSpecKind::Real {
                        default: def,
                        legal_min,
                        legal_max,
                    },
                });
            }
            _ => {}
        }
    }

    let mut outputs = Vec::with_capacity(info.nb_output as usize);
    for idx in 0..info.nb_output {
        let mut out_ptr: *const TaOutputParameterInfo = std::ptr::null();
        if unsafe { (api.get_output_info)(handle, idx, &mut out_ptr) } != TA_SUCCESS
            || out_ptr.is_null()
        {
            return None;
        }
        let out = unsafe { &*out_ptr };
        let pname = unsafe { cstr_to_string(out.param_name) };
        outputs.push(TaOutputSpec {
            index: idx,
            param_type: out.param_type,
            param_name: pname,
            flags: out.flags,
        });
    }

    let display_name = if hint.is_empty() {
        ta_name.to_string()
    } else {
        format!("{} — {}", ta_name, hint)
    };
    let description = if hint.is_empty() {
        format!("Native C TA-Lib {} indicator ({})", ta_name, group)
    } else {
        format!("Native C TA-Lib {}: {} [{}]", ta_name, hint, group)
    };

    Some(TaLibIndicator {
        id: format!("talib_{}", ta_name.to_lowercase()),
        ta_name: ta_name.to_string(),
        ta_name_c,
        display_name,
        category: format!("TA-Lib: {}", group),
        description,
        placement,
        inputs,
        real_input_count,
        opt_inputs,
        outputs,
        reference_lines: default_reference_lines(ta_name, &group),
    })
}

/// Dynamically discover and wrap all native C TA-Lib functions via `libta_lib.so` reflection.
/// Returns an empty vector gracefully if `libta_lib` is not installed on the host.
pub fn discover_talib_indicators() -> Vec<Arc<dyn Indicator>> {
    let Some(api) = load_talib_api() else {
        return Vec::new();
    };

    let mut group_table: *mut TaStringTable = std::ptr::null_mut();
    if unsafe { (api.group_table_alloc)(&mut group_table) } != TA_SUCCESS || group_table.is_null() {
        return Vec::new();
    }

    let mut groups: Vec<String> = Vec::new();
    unsafe {
        let gt = &*group_table;
        if !gt.string.is_null() && gt.size > 0 {
            let slice = std::slice::from_raw_parts(gt.string, gt.size as usize);
            for &gptr in slice {
                let g = cstr_to_string(gptr);
                if !g.is_empty() {
                    groups.push(g);
                }
            }
        }
        (api.group_table_free)(group_table);
    }

    let mut indicators: Vec<Arc<dyn Indicator>> = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for group in groups {
        let Ok(c_group) = CString::new(group.as_str()) else {
            continue;
        };
        let mut func_table: *mut TaStringTable = std::ptr::null_mut();
        if unsafe { (api.func_table_alloc)(c_group.as_ptr(), &mut func_table) } != TA_SUCCESS
            || func_table.is_null()
        {
            continue;
        }
        let mut func_names: Vec<String> = Vec::new();
        unsafe {
            let ft = &*func_table;
            if !ft.string.is_null() && ft.size > 0 {
                let slice = std::slice::from_raw_parts(ft.string, ft.size as usize);
                for &fptr in slice {
                    let f = cstr_to_string(fptr);
                    if !f.is_empty() {
                        func_names.push(f);
                    }
                }
            }
            (api.func_table_free)(func_table);
        }

        for fname in func_names {
            if !seen.insert(fname.clone()) {
                continue;
            }
            if let Some(ind) = inspect_func(api, &fname) {
                indicators.push(Arc::new(ind));
            }
        }
    }

    indicators
}

impl Indicator for TaLibIndicator {
    fn id(&self) -> &str {
        &self.id
    }

    fn name(&self) -> &str {
        &self.display_name
    }

    fn category(&self) -> &str {
        &self.category
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn placement(&self) -> IndicatorPlacement {
        self.placement
    }

    fn param_schema(&self) -> Vec<ParamSchema> {
        self.opt_inputs.iter().map(|o| o.schema.clone()).collect()
    }

    fn compute(
        &self,
        bars: &[OhlcvBar],
        instance_id: &str,
        params: &Value,
    ) -> Result<IndicatorOutput> {
        let api = load_talib_api()
            .ok_or_else(|| anyhow!("TA-Lib shared library is unavailable at runtime"))?;

        let n = bars.len();
        let make_empty_output = || -> IndicatorOutput {
            let series = self
                .outputs
                .iter()
                .enumerate()
                .map(|(i, out)| {
                    let label = clean_output_label(&out.param_name, &self.ta_name, i);
                    let style = output_style(out.flags, i);
                    IndicatorSeries {
                        id: format!("{}_{}", instance_id, out.param_name.to_lowercase()),
                        label,
                        style,
                        points: bars
                            .iter()
                            .map(|b| IndicatorPoint {
                                time: b.time,
                                value: None,
                                color: None,
                            })
                            .collect(),
                    }
                })
                .collect();
            IndicatorOutput {
                indicator_id: self.id.clone(),
                instance_id: instance_id.to_string(),
                title: self.ta_name.clone(),
                placement: self.placement,
                reference_lines: self.reference_lines.clone(),
                series,
            }
        };

        if n == 0 {
            return Ok(make_empty_output());
        }

        let mut handle: *const c_void = std::ptr::null();
        let rc = unsafe { (api.get_func_handle)(self.ta_name_c.as_ptr(), &mut handle) };
        if rc != TA_SUCCESS || handle.is_null() {
            return Err(anyhow!(
                "TA_GetFuncHandle failed for {} (rc={})",
                self.ta_name,
                rc
            ));
        }

        let mut holder_ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (api.param_holder_alloc)(handle, &mut holder_ptr) };
        if rc != TA_SUCCESS || holder_ptr.is_null() {
            return Err(anyhow!(
                "TA_ParamHolderAlloc failed for {} (rc={})",
                self.ta_name,
                rc
            ));
        }
        let guard = ParamHolderGuard {
            api,
            ptr: holder_ptr,
        };

        // Track minperiod/maxperiod for MAVP if present
        let mut mavp_min_p = 2.0f64;
        let mut mavp_max_p = 30.0f64;

        // 1. Set optional parameters
        let mut title_parts: Vec<String> = Vec::new();
        for opt in &self.opt_inputs {
            match opt.kind {
                TaOptSpecKind::Integer {
                    default,
                    legal_min,
                    legal_max,
                } => {
                    let val = param_i64(params, &opt.key, default, legal_min, legal_max);
                    if opt.key == "minperiod" {
                        mavp_min_p = val as f64;
                    } else if opt.key == "maxperiod" {
                        mavp_max_p = val as f64;
                    }
                    let rc = unsafe {
                        (api.set_opt_input_integer)(guard.ptr, opt.index, val as c_int)
                    };
                    if rc != TA_SUCCESS {
                        return Err(anyhow!(
                            "TA_SetOptInputParamInteger failed for {}[{}]={}: rc={}",
                            self.ta_name,
                            opt.key,
                            val,
                            rc
                        ));
                    }
                    title_parts.push(val.to_string());
                }
                TaOptSpecKind::Real {
                    default,
                    legal_min,
                    legal_max,
                } => {
                    let val = param_f64(params, &opt.key, default, legal_min, legal_max);
                    let rc = unsafe { (api.set_opt_input_real)(guard.ptr, opt.index, val) };
                    if rc != TA_SUCCESS {
                        return Err(anyhow!(
                            "TA_SetOptInputParamReal failed for {}[{}]={}: rc={}",
                            self.ta_name,
                            opt.key,
                            val,
                            rc
                        ));
                    }
                    title_parts.push(format!("{:.2}", val));
                }
            }
        }

        // Check lookback early; return empty None-padded series if bar slice is still warming up.
        let mut lookback: c_int = 0;
        if unsafe { (api.get_lookback)(guard.ptr, &mut lookback) } == TA_SUCCESS
            && lookback >= n as c_int
        {
            return Ok(make_empty_output());
        }

        // 2. Materialize contiguous input buffers
        let opens: Vec<f64> = bars.iter().map(|b| b.open).collect();
        let highs: Vec<f64> = bars.iter().map(|b| b.high).collect();
        let lows: Vec<f64> = bars.iter().map(|b| b.low).collect();
        let closes: Vec<f64> = bars.iter().map(|b| b.close).collect();
        let volumes: Vec<f64> = bars.iter().map(|b| b.volume).collect();
        let mavp_fill = 14.0_f64.clamp(mavp_min_p, mavp_max_p.max(mavp_min_p));
        let periods_buf: Vec<f64> = vec![mavp_fill; n];
        let int_closes: Vec<c_int> = closes.iter().map(|&c| c.round() as c_int).collect();

        for inp in &self.inputs {
            let rc = match inp.param_type {
                TA_INPUT_PRICE => unsafe {
                    (api.set_input_price_ptr)(
                        guard.ptr,
                        inp.index,
                        opens.as_ptr(),
                        highs.as_ptr(),
                        lows.as_ptr(),
                        closes.as_ptr(),
                        volumes.as_ptr(),
                        std::ptr::null(),
                    )
                },
                TA_INPUT_REAL => {
                    // Route `MAVP`'s variable-period array to `periods_buf`, two-series functions
                    // (`BETA`, `CORREL`, `MULT`, `SUB`, etc.) to `(high, low)`, and single-series functions to `close`.
                    let ptr = if inp.param_name == "inPeriods" {
                        periods_buf.as_ptr()
                    } else if self.real_input_count == 2 && inp.param_name == "inReal0" {
                        highs.as_ptr()
                    } else if self.real_input_count == 2 && inp.param_name == "inReal1" {
                        lows.as_ptr()
                    } else {
                        closes.as_ptr()
                    };
                    unsafe { (api.set_input_real_ptr)(guard.ptr, inp.index, ptr) }
                }
                TA_INPUT_INTEGER => unsafe {
                    (api.set_input_integer_ptr)(guard.ptr, inp.index, int_closes.as_ptr())
                },
                other => {
                    return Err(anyhow!(
                        "Unsupported TA-Lib input type {} for {}",
                        other,
                        self.ta_name
                    ));
                }
            };
            if rc != TA_SUCCESS {
                return Err(anyhow!(
                    "TA_SetInputParam failed for {}[{}]: rc={}",
                    self.ta_name,
                    inp.param_name,
                    rc
                ));
            }
        }

        // 3. Allocate output buffers
        enum OutBuf {
            Real(Vec<f64>),
            Integer(Vec<c_int>),
        }
        let mut out_bufs: Vec<OutBuf> = Vec::with_capacity(self.outputs.len());
        for out in &self.outputs {
            match out.param_type {
                TA_OUTPUT_REAL => {
                    let mut buf = vec![f64::NAN; n];
                    let rc = unsafe {
                        (api.set_output_real_ptr)(guard.ptr, out.index, buf.as_mut_ptr())
                    };
                    if rc != TA_SUCCESS {
                        return Err(anyhow!(
                            "TA_SetOutputParamRealPtr failed for {}[{}]: rc={}",
                            self.ta_name,
                            out.param_name,
                            rc
                        ));
                    }
                    out_bufs.push(OutBuf::Real(buf));
                }
                TA_OUTPUT_INTEGER => {
                    let mut buf = vec![0 as c_int; n];
                    let rc = unsafe {
                        (api.set_output_integer_ptr)(guard.ptr, out.index, buf.as_mut_ptr())
                    };
                    if rc != TA_SUCCESS {
                        return Err(anyhow!(
                            "TA_SetOutputParamIntegerPtr failed for {}[{}]: rc={}",
                            self.ta_name,
                            out.param_name,
                            rc
                        ));
                    }
                    out_bufs.push(OutBuf::Integer(buf));
                }
                other => {
                    return Err(anyhow!(
                        "Unsupported TA-Lib output type {} for {}",
                        other,
                        self.ta_name
                    ));
                }
            }
        }

        // 4. Invoke TA_CallFunc causally on [0..=n-1]
        let mut out_beg_idx: c_int = 0;
        let mut out_nb_elem: c_int = 0;
        let rc = unsafe {
            (api.call_func)(
                guard.ptr,
                0,
                (n - 1) as c_int,
                &mut out_beg_idx,
                &mut out_nb_elem,
            )
        };
        if rc != TA_SUCCESS {
            return Err(anyhow!(
                "TA_CallFunc failed for {} (n={}, lookback={}, rc={})",
                self.ta_name,
                n,
                lookback,
                rc
            ));
        }

        let beg = out_beg_idx.max(0) as usize;
        let count = out_nb_elem.max(0) as usize;

        // 5. Align outputs strictly at [beg .. beg + count] (zero lookahead!)
        // TA-Lib left-packs valid samples starting at `out_buf[0]`, where `out_buf[0]` corresponds to
        // input bar `out_beg_idx`. Placing `out_buf[k]` at `points[beg + k]` (and leaving `0..beg` as `None`)
        // prevents shifting future values backward by `lookback` bars.
        let mut series = Vec::with_capacity(self.outputs.len());
        for (i, (out, buf)) in self.outputs.iter().zip(out_bufs.iter()).enumerate() {
            let label = clean_output_label(&out.param_name, &self.ta_name, i);
            let style = output_style(out.flags, i);
            let is_histo = matches!(style, SeriesStyle::Histogram { .. });
            let mut points: Vec<IndicatorPoint> = bars
                .iter()
                .map(|b| IndicatorPoint {
                    time: b.time,
                    value: None,
                    color: None,
                })
                .collect();

            match buf {
                OutBuf::Real(vals) => {
                    for (k, &v) in vals.iter().enumerate().take(count) {
                        let bar_idx = beg + k;
                        if bar_idx >= n {
                            break;
                        }
                        if v.is_finite() {
                            points[bar_idx].value = Some(v);
                            if is_histo {
                                points[bar_idx].color = Some(if v >= 0.0 {
                                    "#22c55e".to_string()
                                } else {
                                    "#ef4444".to_string()
                                });
                            }
                        }
                    }
                }
                OutBuf::Integer(vals) => {
                    for (k, &iv) in vals.iter().enumerate().take(count) {
                        let bar_idx = beg + k;
                        if bar_idx >= n {
                            break;
                        }
                        let v = iv as f64;
                        points[bar_idx].value = Some(v);
                        if is_histo {
                            points[bar_idx].color = Some(if v > 0.0 {
                                "#22c55e".to_string()
                            } else if v < 0.0 {
                                "#ef4444".to_string()
                            } else {
                                "#475569".to_string()
                            });
                        }
                    }
                }
            }

            series.push(IndicatorSeries {
                id: format!("{}_{}", instance_id, out.param_name.to_lowercase()),
                label,
                style,
                points,
            });
        }

        let title = if title_parts.is_empty() {
            self.ta_name.clone()
        } else {
            format!("{} ({})", self.ta_name, title_parts.join(", "))
        };

        Ok(IndicatorOutput {
            indicator_id: self.id.clone(),
            instance_id: instance_id.to_string(),
            title,
            placement: self.placement,
            reference_lines: self.reference_lines.clone(),
            series,
        })
    }
}

/// Map TA-Lib output bitflags (`TA_OUT_HISTO`, `TA_OUT_PATTERN_*`, `TA_OUT_DASH_LINE`, `TA_OUT_DOT_LINE`) to a `SeriesStyle`.
fn output_style(flags: c_int, idx: usize) -> SeriesStyle {
    let is_histo = (flags
        & (TA_OUT_HISTO
            | TA_OUT_PATTERN_BOOL
            | TA_OUT_PATTERN_BULL_BEAR
            | TA_OUT_PATTERN_STRENGTH))
        != 0;
    if is_histo {
        SeriesStyle::Histogram {
            up_color: "#22c55e".to_string(),
            down_color: "#ef4444".to_string(),
        }
    } else {
        let color = SERIES_PALETTE[idx % SERIES_PALETTE.len()].to_string();
        let dashed = (flags & (TA_OUT_DASH_LINE | TA_OUT_DOT_LINE)) != 0;
        SeriesStyle::Line {
            color,
            width: if idx == 0 { 2 } else { 1 },
            dashed,
        }
    }
}
