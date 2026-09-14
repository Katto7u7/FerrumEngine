use crate::{CudaDeviceInfo, CudaError, CudaResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CudaQuantizedMatmulDims {
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
    pub block_size: usize,
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::cell::RefCell;
    use std::ffi::{CStr, OsStr};
    use std::mem;
    use std::os::raw::{c_char, c_int, c_uint, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;
    use std::rc::Rc;

    type CUdevice = c_int;
    type CUcontext = *mut c_void;
    type CUdeviceptr = u64;
    type CUmodule = *mut c_void;
    type CUfunction = *mut c_void;
    type CUstream = *mut c_void;
    type CUresult = c_int;

    const CUDA_SUCCESS: CUresult = 0;

    type CuInit = unsafe extern "system" fn(c_uint) -> CUresult;
    type CuDeviceGetCount = unsafe extern "system" fn(*mut c_int) -> CUresult;
    type CuDeviceGet = unsafe extern "system" fn(*mut CUdevice, c_int) -> CUresult;
    type CuDeviceGetName = unsafe extern "system" fn(*mut c_char, c_int, CUdevice) -> CUresult;
    type CuDeviceTotalMem = unsafe extern "system" fn(*mut usize, CUdevice) -> CUresult;
    type CuDeviceComputeCapability =
        unsafe extern "system" fn(*mut c_int, *mut c_int, CUdevice) -> CUresult;
    type CuCtxCreate = unsafe extern "system" fn(*mut CUcontext, c_uint, CUdevice) -> CUresult;
    type CuCtxDestroy = unsafe extern "system" fn(CUcontext) -> CUresult;
    type CuCtxSetCurrent = unsafe extern "system" fn(CUcontext) -> CUresult;
    type CuCtxSynchronize = unsafe extern "system" fn() -> CUresult;
    type CuMemAlloc = unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult;
    type CuMemFree = unsafe extern "system" fn(CUdeviceptr) -> CUresult;
    type CuMemcpyHtoD = unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
    type CuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
    type CuModuleLoadData = unsafe extern "system" fn(*mut CUmodule, *const c_void) -> CUresult;
    type CuModuleUnload = unsafe extern "system" fn(CUmodule) -> CUresult;
    type CuModuleGetFunction =
        unsafe extern "system" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
    type CuLaunchKernel = unsafe extern "system" fn(
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CUresult;

    const MATMUL_F32_FUNCTION: &[u8] = b"ferrum_matmul_f32\0";
    const MATMUL_Q8_F32_FUNCTION: &[u8] = b"ferrum_matmul_q8_f32\0";
    const MATMUL_Q4_F32_FUNCTION: &[u8] = b"ferrum_matmul_q4_f32\0";
    const MATMUL_PTX: &str = concat!(
        r#".version 7.0
.target sm_52
.address_size 64

.visible .entry ferrum_matmul_f32(
    .param .u64 lhs,
    .param .u64 rhs,
    .param .u64 out,
    .param .u32 rows,
    .param .u32 inner,
    .param .u32 cols
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [lhs];
    ld.param.u64 %rd2, [rhs];
    ld.param.u64 %rd3, [out];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [inner];
    ld.param.u32 %r3, [cols];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;

    mov.u32 %r8, %ctaid.y;
    mov.u32 %r9, %ntid.y;
    mov.u32 %r10, %tid.y;
    mad.lo.u32 %r11, %r8, %r9, %r10;

    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra DONE;
    setp.ge.u32 %p2, %r11, %r1;
    @%p2 bra DONE;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r12, 0;

LOOP:
    setp.ge.u32 %p3, %r12, %r2;
    @%p3 bra STORE;

    mad.lo.u32 %r13, %r11, %r2, %r12;
    mul.wide.u32 %rd4, %r13, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];

    mad.lo.u32 %r14, %r12, %r3, %r7;
    mul.wide.u32 %rd6, %r14, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f3, [%rd7];

    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r12, %r12, 1;
    bra LOOP;

STORE:
    mad.lo.u32 %r15, %r11, %r3, %r7;
    mul.wide.u32 %rd8, %r15, 4;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f1;

DONE:
    ret;
}

.visible .entry ferrum_matmul_q8_f32(
    .param .u64 lhs_values,
    .param .u64 lhs_scales,
    .param .u64 rhs,
    .param .u64 out,
    .param .u32 rows,
    .param .u32 inner,
    .param .u32 cols,
    .param .u32 block_size
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [lhs_values];
    ld.param.u64 %rd2, [lhs_scales];
    ld.param.u64 %rd3, [rhs];
    ld.param.u64 %rd4, [out];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [inner];
    ld.param.u32 %r3, [cols];
    ld.param.u32 %r4, [block_size];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r8, %r5, %r6, %r7;

    mov.u32 %r9, %ctaid.y;
    mov.u32 %r10, %ntid.y;
    mov.u32 %r11, %tid.y;
    mad.lo.u32 %r12, %r9, %r10, %r11;

    setp.ge.u32 %p1, %r8, %r3;
    @%p1 bra Q8_DONE;
    setp.ge.u32 %p2, %r12, %r1;
    @%p2 bra Q8_DONE;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r13, 0;

Q8_LOOP:
    setp.ge.u32 %p3, %r13, %r2;
    @%p3 bra Q8_STORE;

    mad.lo.u32 %r14, %r12, %r2, %r13;
    cvt.u64.u32 %rd5, %r14;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.s8 %r15, [%rd6];
    cvt.rn.f32.s32 %f2, %r15;

    div.u32 %r16, %r14, %r4;
    mul.wide.u32 %rd7, %r16, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f3, [%rd8];
    mul.rn.f32 %f2, %f2, %f3;

    mad.lo.u32 %r17, %r13, %r3, %r8;
    mul.wide.u32 %rd9, %r17, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f4, [%rd10];

    fma.rn.f32 %f1, %f2, %f4, %f1;
    add.u32 %r13, %r13, 1;
    bra Q8_LOOP;

Q8_STORE:
    mad.lo.u32 %r18, %r12, %r3, %r8;
    mul.wide.u32 %rd11, %r18, 4;
    add.u64 %rd12, %rd4, %rd11;
    st.global.f32 [%rd12], %f1;

Q8_DONE:
    ret;
}

.visible .entry ferrum_matmul_q4_f32(
    .param .u64 lhs_packed_values,
    .param .u64 lhs_scales,
    .param .u64 rhs,
    .param .u64 out,
    .param .u32 rows,
    .param .u32 inner,
    .param .u32 cols,
    .param .u32 block_size
)
{
    .reg .pred %p<6>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [lhs_packed_values];
    ld.param.u64 %rd2, [lhs_scales];
    ld.param.u64 %rd3, [rhs];
    ld.param.u64 %rd4, [out];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [inner];
    ld.param.u32 %r3, [cols];
    ld.param.u32 %r4, [block_size];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r8, %r5, %r6, %r7;

    mov.u32 %r9, %ctaid.y;
    mov.u32 %r10, %ntid.y;
    mov.u32 %r11, %tid.y;
    mad.lo.u32 %r12, %r9, %r10, %r11;

    setp.ge.u32 %p1, %r8, %r3;
    @%p1 bra Q4_DONE;
    setp.ge.u32 %p2, %r12, %r1;
    @%p2 bra Q4_DONE;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r13, 0;

Q4_LOOP:
    setp.ge.u32 %p3, %r13, %r2;
    @%p3 bra Q4_STORE;

    mad.lo.u32 %r14, %r12, %r2, %r13;
    shr.u32 %r15, %r14, 1;
    cvt.u64.u32 %rd5, %r15;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.u8 %r16, [%rd6];

    and.b32 %r17, %r14, 1;
    setp.ne.u32 %p4, %r17, 0;
    @%p4 shr.u32 %r16, %r16, 4;
    and.b32 %r16, %r16, 15;
    setp.ge.u32 %p5, %r16, 8;
    @%p5 sub.s32 %r16, %r16, 16;
    cvt.rn.f32.s32 %f2, %r16;

    div.u32 %r18, %r14, %r4;
    mul.wide.u32 %rd7, %r18, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f3, [%rd8];
    mul.rn.f32 %f2, %f2, %f3;

    mad.lo.u32 %r19, %r13, %r3, %r8;
    mul.wide.u32 %rd9, %r19, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f4, [%rd10];

    fma.rn.f32 %f1, %f2, %f4, %f1;
    add.u32 %r13, %r13, 1;
    bra Q4_LOOP;

Q4_STORE:
    mad.lo.u32 %r20, %r12, %r3, %r8;
    mul.wide.u32 %rd11, %r20, 4;
    add.u64 %rd12, %rd4, %rd11;
    st.global.f32 [%rd12], %f1;

Q4_DONE:
    ret;
}
"#,
        "\0"
    );

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> c_int;
    }

    #[derive(Debug)]
    pub(crate) struct CudaContextHandle {
        inner: Rc<CudaContextInner>,
    }

    #[derive(Debug)]
    pub(crate) struct CudaBufferHandle {
        context: Rc<CudaContextInner>,
        ptr: CUdeviceptr,
        bytes: usize,
    }

    #[derive(Debug)]
    struct CudaContextInner {
        driver: Rc<DriverApi>,
        context: CUcontext,
        matmul_module: RefCell<Option<CUmodule>>,
    }

    #[derive(Debug)]
    struct DriverApi {
        module: *mut c_void,
        cu_device_get: CuDeviceGet,
        cu_device_get_name: CuDeviceGetName,
        cu_device_total_mem: CuDeviceTotalMem,
        cu_device_compute_capability: CuDeviceComputeCapability,
        cu_ctx_create: CuCtxCreate,
        cu_ctx_destroy: CuCtxDestroy,
        cu_ctx_set_current: CuCtxSetCurrent,
        cu_ctx_synchronize: CuCtxSynchronize,
        cu_mem_alloc: CuMemAlloc,
        cu_mem_free: CuMemFree,
        cu_memcpy_htod: CuMemcpyHtoD,
        cu_memcpy_dtoh: CuMemcpyDtoH,
        cu_module_load_data: CuModuleLoadData,
        cu_module_unload: CuModuleUnload,
        cu_module_get_function: CuModuleGetFunction,
        cu_launch_kernel: CuLaunchKernel,
    }

    impl Clone for CudaContextHandle {
        fn clone(&self) -> Self {
            Self {
                inner: self.inner.clone(),
            }
        }
    }

    pub(crate) fn detect_devices() -> CudaResult<Vec<CudaDeviceInfo>> {
        let driver = DriverApi::load()?;
        driver.devices()
    }

    pub(crate) fn create_context(
        device_index: usize,
    ) -> CudaResult<(CudaContextHandle, CudaDeviceInfo)> {
        let driver = DriverApi::load()?;
        let devices = driver.devices()?;
        let device_info = devices.get(device_index).cloned().ok_or_else(|| {
            CudaError::InvalidInput(format!("CUDA device {device_index} not found"))
        })?;
        let device = driver.device(device_index)?;
        let mut context = ptr::null_mut();

        // SAFETY: `context` is a valid out pointer, `device` was returned by
        // the same CUDA driver, and flags=0 requests the default context mode.
        check("cuCtxCreate_v2", unsafe {
            (driver.cu_ctx_create)(&mut context, 0, device)
        })?;

        Ok((
            CudaContextHandle {
                inner: Rc::new(CudaContextInner {
                    driver,
                    context,
                    matmul_module: RefCell::new(None),
                }),
            },
            device_info,
        ))
    }

    impl CudaContextHandle {
        pub(crate) fn alloc(&self, bytes: usize) -> CudaResult<CudaBufferHandle> {
            self.inner.set_current()?;
            let mut ptr = 0;

            // SAFETY: `ptr` is a valid out pointer and CUDA validates the byte
            // count before allocating device memory.
            check("cuMemAlloc_v2", unsafe {
                (self.inner.driver.cu_mem_alloc)(&mut ptr, bytes)
            })?;

            Ok(CudaBufferHandle {
                context: self.inner.clone(),
                ptr,
                bytes,
            })
        }

        pub(crate) fn launch_matmul_f32(
            &self,
            lhs: &CudaBufferHandle,
            rhs: &CudaBufferHandle,
            out: &CudaBufferHandle,
            rows: usize,
            inner: usize,
            cols: usize,
        ) -> CudaResult<()> {
            self.inner.set_current()?;
            lhs.ensure_context(&self.inner)?;
            rhs.ensure_context(&self.inner)?;
            out.ensure_context(&self.inner)?;

            let function = self.inner.matmul_function(MATMUL_F32_FUNCTION)?;
            let mut lhs_ptr = lhs.ptr;
            let mut rhs_ptr = rhs.ptr;
            let mut out_ptr = out.ptr;
            let mut rows = u32::try_from(rows)
                .map_err(|_| CudaError::InvalidInput("CUDA rows overflow u32".to_owned()))?;
            let mut inner = u32::try_from(inner)
                .map_err(|_| CudaError::InvalidInput("CUDA inner overflow u32".to_owned()))?;
            let mut cols = u32::try_from(cols)
                .map_err(|_| CudaError::InvalidInput("CUDA cols overflow u32".to_owned()))?;
            let block_x = 16u32;
            let block_y = 16u32;
            let grid_x = cols.div_ceil(block_x);
            let grid_y = rows.div_ceil(block_y);
            let mut params = [
                (&mut lhs_ptr as *mut CUdeviceptr).cast::<c_void>(),
                (&mut rhs_ptr as *mut CUdeviceptr).cast::<c_void>(),
                (&mut out_ptr as *mut CUdeviceptr).cast::<c_void>(),
                (&mut rows as *mut u32).cast::<c_void>(),
                (&mut inner as *mut u32).cast::<c_void>(),
                (&mut cols as *mut u32).cast::<c_void>(),
            ];

            // SAFETY: the module/function were loaded into the current context,
            // kernel parameter pointers refer to stack values that live for the
            // duration of the synchronous launch call, and grid/block dimensions
            // cover the validated output matrix.
            check("cuLaunchKernel", unsafe {
                (self.inner.driver.cu_launch_kernel)(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    block_x,
                    block_y,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            })?;
            self.inner.synchronize()
        }

        pub(crate) fn launch_matmul_q8_f32(
            &self,
            lhs_values: &CudaBufferHandle,
            lhs_scales: &CudaBufferHandle,
            rhs: &CudaBufferHandle,
            out: &CudaBufferHandle,
            dims: CudaQuantizedMatmulDims,
        ) -> CudaResult<()> {
            self.inner.set_current()?;
            lhs_values.ensure_context(&self.inner)?;
            lhs_scales.ensure_context(&self.inner)?;
            rhs.ensure_context(&self.inner)?;
            out.ensure_context(&self.inner)?;

            let function = self.inner.matmul_function(MATMUL_Q8_F32_FUNCTION)?;
            let mut lhs_values_ptr = lhs_values.ptr;
            let mut lhs_scales_ptr = lhs_scales.ptr;
            let mut rhs_ptr = rhs.ptr;
            let mut out_ptr = out.ptr;
            let mut rows = u32::try_from(dims.rows)
                .map_err(|_| CudaError::InvalidInput("CUDA rows overflow u32".to_owned()))?;
            let mut inner = u32::try_from(dims.inner)
                .map_err(|_| CudaError::InvalidInput("CUDA inner overflow u32".to_owned()))?;
            let mut cols = u32::try_from(dims.cols)
                .map_err(|_| CudaError::InvalidInput("CUDA cols overflow u32".to_owned()))?;
            let mut block_size = u32::try_from(dims.block_size)
                .map_err(|_| CudaError::InvalidInput("CUDA block_size overflow u32".to_owned()))?;
            let block_x = 16u32;
            let block_y = 16u32;
            let grid_x = cols.div_ceil(block_x);
            let grid_y = rows.div_ceil(block_y);
            let mut params = [
                (&mut lhs_values_ptr as *mut CUdeviceptr).cast::<c_void>(),
                (&mut lhs_scales_ptr as *mut CUdeviceptr).cast::<c_void>(),
                (&mut rhs_ptr as *mut CUdeviceptr).cast::<c_void>(),
                (&mut out_ptr as *mut CUdeviceptr).cast::<c_void>(),
                (&mut rows as *mut u32).cast::<c_void>(),
                (&mut inner as *mut u32).cast::<c_void>(),
                (&mut cols as *mut u32).cast::<c_void>(),
                (&mut block_size as *mut u32).cast::<c_void>(),
            ];

            // SAFETY: the module/function were loaded into the current context,
            // kernel parameter pointers refer to stack values that live for the
            // duration of the synchronous launch call, and buffers have already
            // been validated by the safe wrapper.
            check("cuLaunchKernel", unsafe {
                (self.inner.driver.cu_launch_kernel)(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    block_x,
                    block_y,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            })?;
            self.inner.synchronize()
        }

        pub(crate) fn launch_matmul_q4_f32(
            &self,
            lhs_packed_values: &CudaBufferHandle,
            lhs_scales: &CudaBufferHandle,
            rhs: &CudaBufferHandle,
            out: &CudaBufferHandle,
            dims: CudaQuantizedMatmulDims,
        ) -> CudaResult<()> {
            self.inner.set_current()?;
            lhs_packed_values.ensure_context(&self.inner)?;
            lhs_scales.ensure_context(&self.inner)?;
            rhs.ensure_context(&self.inner)?;
            out.ensure_context(&self.inner)?;

            let function = self.inner.matmul_function(MATMUL_Q4_F32_FUNCTION)?;
            let mut lhs_packed_values_ptr = lhs_packed_values.ptr;
            let mut lhs_scales_ptr = lhs_scales.ptr;
            let mut rhs_ptr = rhs.ptr;
            let mut out_ptr = out.ptr;
            let mut rows = u32::try_from(dims.rows)
                .map_err(|_| CudaError::InvalidInput("CUDA rows overflow u32".to_owned()))?;
            let mut inner = u32::try_from(dims.inner)
                .map_err(|_| CudaError::InvalidInput("CUDA inner overflow u32".to_owned()))?;
            let mut cols = u32::try_from(dims.cols)
                .map_err(|_| CudaError::InvalidInput("CUDA cols overflow u32".to_owned()))?;
            let mut block_size = u32::try_from(dims.block_size)
                .map_err(|_| CudaError::InvalidInput("CUDA block_size overflow u32".to_owned()))?;
            let block_x = 16u32;
            let block_y = 16u32;
            let grid_x = cols.div_ceil(block_x);
            let grid_y = rows.div_ceil(block_y);
            let mut params = [
                (&mut lhs_packed_values_ptr as *mut CUdeviceptr).cast::<c_void>(),
                (&mut lhs_scales_ptr as *mut CUdeviceptr).cast::<c_void>(),
                (&mut rhs_ptr as *mut CUdeviceptr).cast::<c_void>(),
                (&mut out_ptr as *mut CUdeviceptr).cast::<c_void>(),
                (&mut rows as *mut u32).cast::<c_void>(),
                (&mut inner as *mut u32).cast::<c_void>(),
                (&mut cols as *mut u32).cast::<c_void>(),
                (&mut block_size as *mut u32).cast::<c_void>(),
            ];

            // SAFETY: the module/function were loaded into the current context,
            // kernel parameter pointers refer to stack values that live for the
            // duration of the synchronous launch call, and buffers have already
            // been validated by the safe wrapper.
            check("cuLaunchKernel", unsafe {
                (self.inner.driver.cu_launch_kernel)(
                    function,
                    grid_x,
                    grid_y,
                    1,
                    block_x,
                    block_y,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            })?;
            self.inner.synchronize()
        }
    }

    impl CudaBufferHandle {
        pub(crate) fn bytes(&self) -> usize {
            self.bytes
        }

        pub(crate) fn copy_from_host(&self, bytes: &[u8]) -> CudaResult<()> {
            if bytes.len() != self.bytes {
                return Err(CudaError::LengthMismatch {
                    argument: "host bytes",
                    expected: self.bytes,
                    actual: bytes.len(),
                });
            }

            self.context.set_current()?;
            // SAFETY: the device pointer belongs to this context, and the host
            // byte slice is valid for `self.bytes` bytes.
            check("cuMemcpyHtoD_v2", unsafe {
                (self.context.driver.cu_memcpy_htod)(
                    self.ptr,
                    bytes.as_ptr().cast::<c_void>(),
                    self.bytes,
                )
            })?;
            self.context.synchronize()
        }

        pub(crate) fn copy_to_host(&self, bytes: &mut [u8]) -> CudaResult<()> {
            if bytes.len() != self.bytes {
                return Err(CudaError::LengthMismatch {
                    argument: "host bytes",
                    expected: self.bytes,
                    actual: bytes.len(),
                });
            }

            self.context.set_current()?;
            // SAFETY: the device pointer belongs to this context, and the host
            // byte slice is valid for `self.bytes` bytes.
            check("cuMemcpyDtoH_v2", unsafe {
                (self.context.driver.cu_memcpy_dtoh)(
                    bytes.as_mut_ptr().cast::<c_void>(),
                    self.ptr,
                    self.bytes,
                )
            })?;
            self.context.synchronize()
        }

        fn ensure_context(&self, context: &Rc<CudaContextInner>) -> CudaResult<()> {
            if Rc::ptr_eq(&self.context, context) {
                Ok(())
            } else {
                Err(CudaError::InvalidInput(
                    "CUDA buffers belong to a different context".to_owned(),
                ))
            }
        }
    }

    impl Drop for CudaBufferHandle {
        fn drop(&mut self) {
            let _ = self.context.set_current();
            // SAFETY: the pointer was allocated by `cuMemAlloc_v2` in this
            // context. Drop cannot report errors, so failures are ignored.
            let _ = unsafe { (self.context.driver.cu_mem_free)(self.ptr) };
        }
    }

    impl CudaContextInner {
        fn set_current(&self) -> CudaResult<()> {
            // SAFETY: `self.context` is owned by this handle and remains valid
            // until `Drop` destroys it.
            check("cuCtxSetCurrent", unsafe {
                (self.driver.cu_ctx_set_current)(self.context)
            })
        }

        fn synchronize(&self) -> CudaResult<()> {
            // SAFETY: synchronization operates on the current context, which is
            // set before callers invoke this method.
            check("cuCtxSynchronize", unsafe {
                (self.driver.cu_ctx_synchronize)()
            })
        }

        fn matmul_function(&self, name: &'static [u8]) -> CudaResult<CUfunction> {
            self.set_current()?;
            let cached_module = *self.matmul_module.borrow();
            let module = if let Some(module) = cached_module {
                module
            } else {
                let mut module = ptr::null_mut();
                // SAFETY: `module` is a valid out pointer, and the PTX image is
                // static and null-terminated for the CUDA driver JIT.
                check("cuModuleLoadData", unsafe {
                    (self.driver.cu_module_load_data)(
                        &mut module,
                        MATMUL_PTX.as_ptr().cast::<c_void>(),
                    )
                })?;
                *self.matmul_module.borrow_mut() = Some(module);
                module
            };

            let mut function = ptr::null_mut();
            // SAFETY: `module` is loaded in this context and the function name
            // is a null-terminated C string.
            check("cuModuleGetFunction", unsafe {
                (self.driver.cu_module_get_function)(
                    &mut function,
                    module,
                    name.as_ptr().cast::<c_char>(),
                )
            })?;
            Ok(function)
        }
    }

    impl Drop for CudaContextInner {
        fn drop(&mut self) {
            let _ = self.set_current();
            if let Some(module) = self.matmul_module.get_mut().take() {
                // SAFETY: the module was loaded into this context by
                // `cuModuleLoadData`. Drop cannot report errors.
                let _ = unsafe { (self.driver.cu_module_unload)(module) };
            }
            // SAFETY: the context was created by `cuCtxCreate_v2` and is owned
            // by this object. Drop cannot report errors, so failures are ignored.
            let _ = unsafe { (self.driver.cu_ctx_destroy)(self.context) };
        }
    }

    impl DriverApi {
        fn load() -> CudaResult<Rc<Self>> {
            let dll_name = wide_null("nvcuda.dll");
            // SAFETY: `dll_name` is a null-terminated UTF-16 Windows path.
            let module = unsafe { LoadLibraryW(dll_name.as_ptr()) };
            if module.is_null() {
                return Err(CudaError::NotAvailable(
                    "nvcuda.dll could not be loaded".to_owned(),
                ));
            }

            // SAFETY: all loaded symbols are resolved from the CUDA driver DLL
            // and cast to their documented Driver API signatures.
            let cu_init: CuInit = unsafe { load_symbol(module, b"cuInit\0")? };
            let cu_device_get_count: CuDeviceGetCount =
                unsafe { load_symbol(module, b"cuDeviceGetCount\0")? };
            let api = Rc::new(Self {
                module,
                cu_device_get: unsafe { load_symbol(module, b"cuDeviceGet\0")? },
                cu_device_get_name: unsafe { load_symbol(module, b"cuDeviceGetName\0")? },
                cu_device_total_mem: unsafe { load_symbol(module, b"cuDeviceTotalMem_v2\0")? },
                cu_device_compute_capability: unsafe {
                    load_symbol(module, b"cuDeviceComputeCapability\0")?
                },
                cu_ctx_create: unsafe { load_symbol(module, b"cuCtxCreate_v2\0")? },
                cu_ctx_destroy: unsafe { load_symbol(module, b"cuCtxDestroy_v2\0")? },
                cu_ctx_set_current: unsafe { load_symbol(module, b"cuCtxSetCurrent\0")? },
                cu_ctx_synchronize: unsafe { load_symbol(module, b"cuCtxSynchronize\0")? },
                cu_mem_alloc: unsafe { load_symbol(module, b"cuMemAlloc_v2\0")? },
                cu_mem_free: unsafe { load_symbol(module, b"cuMemFree_v2\0")? },
                cu_memcpy_htod: unsafe { load_symbol(module, b"cuMemcpyHtoD_v2\0")? },
                cu_memcpy_dtoh: unsafe { load_symbol(module, b"cuMemcpyDtoH_v2\0")? },
                cu_module_load_data: unsafe { load_symbol(module, b"cuModuleLoadData\0")? },
                cu_module_unload: unsafe { load_symbol(module, b"cuModuleUnload\0")? },
                cu_module_get_function: unsafe { load_symbol(module, b"cuModuleGetFunction\0")? },
                cu_launch_kernel: unsafe { load_symbol(module, b"cuLaunchKernel\0")? },
            });

            // SAFETY: `cuInit` and `cuDeviceGetCount` were resolved from the
            // driver DLL and are called with valid arguments.
            check("cuInit", unsafe { cu_init(0) })?;
            let mut count = 0;
            check("cuDeviceGetCount", unsafe {
                cu_device_get_count(&mut count)
            })?;
            if count == 0 {
                return Err(CudaError::NotAvailable(
                    "CUDA driver reported zero devices".to_owned(),
                ));
            }

            Ok(api)
        }

        fn devices(&self) -> CudaResult<Vec<CudaDeviceInfo>> {
            let mut devices = Vec::new();
            let mut index = 0;
            loop {
                match self.device(index) {
                    Ok(device) => devices.push(self.device_info(index, device)?),
                    Err(CudaError::Driver { .. }) if !devices.is_empty() => break,
                    Err(error) => return Err(error),
                }
                index += 1;
            }
            Ok(devices)
        }

        fn device(&self, index: usize) -> CudaResult<CUdevice> {
            let mut device = 0;
            let index = c_int::try_from(index)
                .map_err(|_| CudaError::InvalidInput("CUDA device index overflow".to_owned()))?;
            // SAFETY: `device` is a valid out pointer and `index` is bounded by
            // the caller or checked by the CUDA driver.
            check("cuDeviceGet", unsafe {
                (self.cu_device_get)(&mut device, index)
            })?;
            Ok(device)
        }

        fn device_info(&self, index: usize, device: CUdevice) -> CudaResult<CudaDeviceInfo> {
            let mut name = [0 as c_char; 128];
            let mut total_memory_bytes = 0usize;
            let mut major = 0;
            let mut minor = 0;

            // SAFETY: all out pointers reference stack locals with the expected
            // sizes for the CUDA Driver API.
            check("cuDeviceGetName", unsafe {
                (self.cu_device_get_name)(name.as_mut_ptr(), name.len() as c_int, device)
            })?;
            check("cuDeviceTotalMem_v2", unsafe {
                (self.cu_device_total_mem)(&mut total_memory_bytes, device)
            })?;
            check("cuDeviceComputeCapability", unsafe {
                (self.cu_device_compute_capability)(&mut major, &mut minor, device)
            })?;

            // SAFETY: CUDA writes a null-terminated device name into `name`.
            let name = unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .into_owned();

            Ok(CudaDeviceInfo {
                index,
                name,
                total_memory_bytes: Some(total_memory_bytes),
                compute_capability: Some(format!("{major}.{minor}")),
            })
        }
    }

    impl Drop for DriverApi {
        fn drop(&mut self) {
            // SAFETY: `module` was returned by `LoadLibraryW` and is released
            // once the final Arc handle is dropped.
            let _ = unsafe { FreeLibrary(self.module) };
        }
    }

    unsafe fn load_symbol<T: Copy>(module: *mut c_void, name: &'static [u8]) -> CudaResult<T> {
        // SAFETY: `name` is provided by callers as a static null-terminated C
        // string. `module` is a handle returned by `LoadLibraryW`.
        let symbol = unsafe { GetProcAddress(module, name.as_ptr().cast::<c_char>()) };
        if symbol.is_null() {
            return Err(CudaError::NotAvailable(format!(
                "CUDA driver symbol {} could not be loaded",
                String::from_utf8_lossy(&name[..name.len().saturating_sub(1)])
            )));
        }

        // SAFETY: callers choose `T` to match the symbol's documented function
        // pointer type.
        Ok(unsafe { mem::transmute_copy(&symbol) })
    }

    fn check(function: &'static str, result: CUresult) -> CudaResult<()> {
        if result == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CudaError::Driver {
                function,
                code: result,
            })
        }
    }

    fn wide_null(value: &str) -> Vec<u16> {
        OsStr::new(value).encode_wide().chain([0]).collect()
    }
}

#[cfg(not(windows))]
mod platform {
    use super::*;

    #[derive(Debug, Clone)]
    pub(crate) struct CudaContextHandle;

    #[derive(Debug)]
    pub(crate) struct CudaBufferHandle;

    pub(crate) fn detect_devices() -> CudaResult<Vec<CudaDeviceInfo>> {
        Err(CudaError::NotAvailable(
            "CUDA driver loading is currently implemented only on Windows".to_owned(),
        ))
    }

    pub(crate) fn create_context(
        _device_index: usize,
    ) -> CudaResult<(CudaContextHandle, CudaDeviceInfo)> {
        Err(CudaError::NotAvailable(
            "CUDA context creation is currently implemented only on Windows".to_owned(),
        ))
    }

    impl CudaContextHandle {
        pub(crate) fn alloc(&self, _bytes: usize) -> CudaResult<CudaBufferHandle> {
            Err(CudaError::NotAvailable(
                "CUDA allocation is currently implemented only on Windows".to_owned(),
            ))
        }

        pub(crate) fn launch_matmul_f32(
            &self,
            _lhs: &CudaBufferHandle,
            _rhs: &CudaBufferHandle,
            _out: &CudaBufferHandle,
            _rows: usize,
            _inner: usize,
            _cols: usize,
        ) -> CudaResult<()> {
            Err(CudaError::NotAvailable(
                "CUDA kernel launches are currently implemented only on Windows".to_owned(),
            ))
        }

        pub(crate) fn launch_matmul_q8_f32(
            &self,
            _lhs_values: &CudaBufferHandle,
            _lhs_scales: &CudaBufferHandle,
            _rhs: &CudaBufferHandle,
            _out: &CudaBufferHandle,
            _dims: CudaQuantizedMatmulDims,
        ) -> CudaResult<()> {
            Err(CudaError::NotAvailable(
                "CUDA kernel launches are currently implemented only on Windows".to_owned(),
            ))
        }

        pub(crate) fn launch_matmul_q4_f32(
            &self,
            _lhs_packed_values: &CudaBufferHandle,
            _lhs_scales: &CudaBufferHandle,
            _rhs: &CudaBufferHandle,
            _out: &CudaBufferHandle,
            _dims: CudaQuantizedMatmulDims,
        ) -> CudaResult<()> {
            Err(CudaError::NotAvailable(
                "CUDA kernel launches are currently implemented only on Windows".to_owned(),
            ))
        }
    }

    impl CudaBufferHandle {
        pub(crate) fn bytes(&self) -> usize {
            0
        }

        pub(crate) fn copy_from_host(&self, _bytes: &[u8]) -> CudaResult<()> {
            Err(CudaError::NotAvailable(
                "CUDA transfers are currently implemented only on Windows".to_owned(),
            ))
        }

        pub(crate) fn copy_to_host(&self, _bytes: &mut [u8]) -> CudaResult<()> {
            Err(CudaError::NotAvailable(
                "CUDA transfers are currently implemented only on Windows".to_owned(),
            ))
        }
    }
}

pub(crate) use platform::*;
