/* From mingw-w64-crt/crt/loadcfg.S (public domain). */
#if !defined(__MINGW32__) || !defined(__clang__)
#error This load configuration is for the canonical LLVM-MinGW toolchain.
#endif
#if (!defined(__x86_64__) && !defined(__aarch64__)) || defined(__arm64ec__)
#error This load configuration supports Windows AMD64 and ARM64.
#endif
#ifndef DEWARPER_DEPENDENT_LOAD_FLAGS
#define DEWARPER_DEPENDENT_LOAD_FLAGS 0
#endif

    .section .rdata,"dr"
    .globl _load_config_used
    .balign 8
_load_config_used:
    .long _load_config_used__end - _load_config_used /* Size */
    .long 0 /* TimeDateStamp */
    .short 0 /* MajorVersion */
    .short 0 /* MinorVersion */
    .long 0 /* GlobalFlagsClear */
    .long 0 /* GlobalFlagsSet */
    .long 0 /* CriticalSectionDefaultTimeout */
    .quad 0 /* DeCommitFreeBlockThreshold */
    .quad 0 /* DeCommitTotalFreeThreshold */
    .quad 0 /* LockPrefixTable */
    .quad 0 /* MaximumAllocationSize */
    .quad 0 /* VirtualMemoryThreshold */
    .quad 0 /* ProcessAffinityMask */
    .long 0 /* ProcessHeapFlags */
    .short 0 /* CSDVersion */
    .short DEWARPER_DEPENDENT_LOAD_FLAGS /* DependentLoadFlags */
    .quad 0 /* EditList */
    .quad 0 /* SecurityCookie */
    .quad 0 /* SEHandlerTable */
    .quad 0 /* SEHandlerCount */
    .quad __guard_check_icall_fptr /* GuardCFCheckFunction */
#if defined(__x86_64__)
    .quad __guard_dispatch_icall_fptr /* GuardCFCheckDispatch */
#else
    .quad 0 /* GuardCFCheckDispatch */
#endif
    .quad __guard_fids_table /* GuardCFFunctionTable */
    .quad __guard_fids_count /* GuardCFFunctionCount */
    .long __guard_flags + 0x800 /* IMAGE_GUARD_SECURITY_COOKIE_UNUSED */
    .short 0 /* CodeIntegrity_Flags */
    .short 0 /* CodeIntegrity_Catalog */
    .long 0 /* CodeIntegrity_CatalogOffset */
    .long 0 /* CodeIntegrity_Reserved */
    .quad __guard_iat_table /* GuardAddressTakenIatEntryTable */
    .quad __guard_iat_count /* GuardAddressTakenIatEntryCount */
    .quad __guard_longjmp_table /* GuardLongJumpTargetTable */
    .quad __guard_longjmp_count /* GuardLongJumpTargetCount */
    .quad 0 /* DynamicValueRelocTable */
    .quad 0 /* CHPEMetadataPointer */
    .quad 0 /* GuardRFFailureRoutine */
    .quad 0 /* GuardRFFailureRoutineFunctionPointer */
    .long 0 /* DynamicValueRelocTableOffset */
    .short 0 /* DynamicValueRelocTableSection */
    .short 0 /* Reserved2 */
    .quad 0 /* GuardRFVerifyStackPointerFunctionPointer */
    .long 0 /* HotPatchTableOffset */
    .long 0 /* Reserved3 */
    .quad 0 /* EnclaveConfigurationPointer */
    .quad 0 /* VolatileMetadataPointer */
    .quad __guard_eh_cont_table /* GuardEHContinuationTable */
    .quad __guard_eh_cont_count /* GuardEHContinuationCount */
    .quad 0 /* GuardXFGCheckFunctionPointer */
    .quad 0 /* GuardXFGDispatchFunctionPointer */
    .quad 0 /* GuardXFGTableDispatchFunctionPointer */
    .quad 0 /* CastGuardOsDeterminedFailureMode */
_load_config_used__end:
