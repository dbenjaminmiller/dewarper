!include LogicLib.nsh
!include FileFunc.nsh
!include MUI2.nsh
!include nsDialogs.nsh
!include TextFunc.nsh
!include WinVer.nsh
!include x64.nsh
!include "${FILES}"

!ifdef SIGN
  !finalize '${SIGN} "%1"'
  !uninstfinalize '${SIGN} "%1"'
!endif

!define NAME "Dewarper"
!define PUBLISHER "Daniel Benjamin Miller"
!define PROGRAM "dewarper.exe"
!define PROJECT_TYPE "org.dbmiller.dewarper.Project"
!define APPLICATION_KEY "Software\org.dbmiller.dewarper"
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\${NAME}"
!define LIST "installed-files.txt"

Unicode true
ManifestDPIAware true
RequestExecutionLevel user
SetCompressor /SOLID lzma
Name "${NAME}"
OutFile "${OUTPUT}"
InstallDir "$LOCALAPPDATA\Programs\${NAME}"
BrandingText "${NAME} ${VERSION}"
VIProductVersion "${NUMERIC_VERSION}"
VIAddVersionKey ProductName "${NAME}"
VIAddVersionKey CompanyName "${PUBLISHER}"
VIAddVersionKey ProductVersion "${VERSION}"
VIAddVersionKey FileVersion "${VERSION}"
VIAddVersionKey FileDescription "${NAME} ${VERSION} Setup"
VIAddVersionKey LegalCopyright "© 2026 ${PUBLISHER}"

Var Update
Var AllUsers
Var Elevated
Var AllUsersButton

!define MUI_ICON "dewarper.ico"
!define MUI_UNICON "dewarper.ico"
!define MUI_ABORTWARNING
!define MULTIUSER_INSTALLMODEPAGE
!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipWhenUpdating
!insertmacro MUI_PAGE_WELCOME
Page custom ChooseUsers UsersChosen
!insertmacro MUI_PAGE_INSTFILES
!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipWhenUpdating
!define MUI_FINISHPAGE_RUN "$INSTDIR\${PROGRAM}"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!include "${MESSAGES}"

!macro OPTION NAME RESULT
  ClearErrors
  ${GetOptions} $0 "${NAME}" $1
  ${IfNot} ${Errors}
    StrCpy ${RESULT} 1
  ${EndIf}
!macroend

Function .onInit
  SetRegView 64
  ${IfNot} ${AtLeastBuild} 10240
    MessageBox MB_ICONSTOP "$(NeedsWindows10)" /SD IDOK
    Abort
  ${EndIf}
  !if ${ARCH} == arm64
    ${IfNot} ${IsNativeARM64}
      MessageBox MB_ICONSTOP "$(NeedsArm64)" /SD IDOK
      Abort
    ${EndIf}
  !else
    ${IfNot} ${IsNativeAMD64}
    ${AndIfNot} ${IsNativeARM64}
      MessageBox MB_ICONSTOP "$(Needs64Bit)" /SD IDOK
      Abort
    ${EndIf}
  !endif
  ReadRegStr $0 HKCU "${UNINSTALL_KEY}" "InstallLocation"
  ReadRegStr $1 HKLM "${UNINSTALL_KEY}" "InstallLocation"
  ${If} $0 == ""
  ${AndIf} $1 != ""
    StrCpy $AllUsers 1
  ${EndIf}
  ${GetParameters} $0
  !insertmacro OPTION "/ALLUSERS" $AllUsers
  !insertmacro OPTION "/ELEVATED" $Elevated
  !insertmacro OPTION "/UPDATE" $Update
  ${If} $Update$Elevated != ""
    SetAutoClose true
  ${EndIf}
FunctionEnd

Function SkipWhenUpdating
  ${If} $Update$Elevated != ""
    Abort
  ${EndIf}
FunctionEnd

Function ChooseUsers
  Call SkipWhenUpdating
  !insertmacro MUI_HEADER_TEXT "$(MULTIUSER_TEXT_INSTALLMODE_TITLE)" "$(MULTIUSER_TEXT_INSTALLMODE_SUBTITLE)"
  nsDialogs::Create 1018
  Pop $0
  ${NSD_CreateLabel} 0 2u 100% 42u "$(MULTIUSER_INNERTEXT_INSTALLMODE_TOP)"
  Pop $0
  ${NSD_CreateRadioButton} 15u 50u -15u 10u "$(MULTIUSER_INNERTEXT_INSTALLMODE_CURRENTUSER)"
  Pop $0
  ${NSD_OnClick} $0 ShowShield
  ${NSD_CreateRadioButton} 15u 70u -15u 10u "$(MULTIUSER_INNERTEXT_INSTALLMODE_ALLUSERS)"
  Pop $AllUsersButton
  ${NSD_OnClick} $AllUsersButton ShowShield
  ${If} $AllUsers == 1
    StrCpy $0 $AllUsersButton
  ${EndIf}
  ${NSD_Check} $0
  Push $0
  Call ShowShield
  nsDialogs::Show
FunctionEnd

Function ShowShield
  Pop $0
  ${NSD_GetState} $AllUsersButton $0
  SendMessage $mui.Button.Next ${BCM_SETSHIELD} 0 $0
FunctionEnd

Function UsersChosen
  ${NSD_GetState} $AllUsersButton $AllUsers
  SendMessage $mui.Button.Next ${BCM_SETSHIELD} 0 0
FunctionEnd

Function InstallElevated
  StrCpy $0 "/ALLUSERS /ELEVATED"
  ${If} ${Silent}
    StrCpy $0 "$0 /S"
  ${EndIf}
  HideWindow
  ClearErrors
  ExecShellWait "runas" "$EXEPATH" "$0"
  ${If} ${Errors}
    StrCpy $1 ""
  ${Else}
    ReadRegStr $1 HKLM "${UNINSTALL_KEY}" "DisplayVersion"
  ${EndIf}
  BringToFront
  ${If} $1 != "${VERSION}"
    Abort
  ${EndIf}
FunctionEnd

Function RemoveOwnCopy
  ReadRegStr $0 HKCU "${UNINSTALL_KEY}" "InstallLocation"
  ${If} $0 != ""
    ExecWait '"$0\uninstall.exe" /S _?=$0'
    Delete "$0\uninstall.exe"
    RMDir "$0"
  ${EndIf}
FunctionEnd

!macro WAIT_FOR_PROGRAMS PREFIX MESSAGE
  Function ${PREFIX}WaitFor
    Pop $R0
    ${ForEach} $0 1 40 + 1
      ${IfNot} ${FileExists} "$INSTDIR\$R0"
        Return
      ${EndIf}
      ClearErrors
      FileOpen $1 "$INSTDIR\$R0" a
      ${IfNot} ${Errors}
        FileClose $1
        Return
      ${EndIf}
      Sleep 500
    ${Next}
    MessageBox MB_ICONSTOP "$(${MESSAGE})" /SD IDOK
    Abort
  FunctionEnd

  Function ${PREFIX}WaitForPrograms
    Push "${PROGRAM}"
    Call ${PREFIX}WaitFor
    Push autodewarp.exe
    Call ${PREFIX}WaitFor
    Push autodewarp-batch.exe
    Call ${PREFIX}WaitFor
  FunctionEnd
!macroend
!insertmacro WAIT_FOR_PROGRAMS "" RunningWhenInstalling
!insertmacro WAIT_FOR_PROGRAMS "un." RunningWhenUninstalling

!macro REMOVE_LISTED LINE
  ${TrimNewLines} "${LINE}" $R1
  StrCpy $R2 $R1 "" -1
  ${If} $R1 == ""
  ${ElseIf} $R2 == "\"
    RMDir "$INSTDIR\$R1"
  ${Else}
    Delete "$INSTDIR\$R1"
  ${EndIf}
!macroend

Function RemoveStale
  !insertmacro REMOVE_LISTED $9
  Push $0
FunctionEnd

Function un.RemoveListed
  !insertmacro REMOVE_LISTED $R9
  Push $0
FunctionEnd

Section
  ${If} $AllUsers == 1
    SetShellVarContext all
    StrCpy $INSTDIR "$PROGRAMFILES64\${NAME}"
    UserInfo::GetAccountType
    Pop $0
    ${If} $0 != "Admin"
      Call InstallElevated
      Call RemoveOwnCopy
      Return
    ${EndIf}
  ${Else}
    SetShellVarContext current
  ${EndIf}
  Call WaitForPrograms
  Delete "$INSTDIR\${LIST}.previous"
  Rename "$INSTDIR\${LIST}" "$INSTDIR\${LIST}.previous"
  SetOutPath "$INSTDIR"
  File /r "${STAGE}/*"
  FileOpen $0 "$INSTDIR\${LIST}" w
  !insertmacro INSTALLED_FILES $0
  FileClose $0
  ${If} ${FileExists} "$INSTDIR\${LIST}.previous"
    ${TextCompare} "$INSTDIR\${LIST}.previous" "$INSTDIR\${LIST}" "SlowDiff" RemoveStale
    Delete "$INSTDIR\${LIST}.previous"
  ${EndIf}
  WriteUninstaller "$INSTDIR\uninstall.exe"
  CreateShortcut "$SMPROGRAMS\${NAME}.lnk" "$INSTDIR\${PROGRAM}"

  WriteRegStr SHCTX "Software\Classes\${PROJECT_TYPE}" "" "${NAME} project"
  WriteRegStr SHCTX "Software\Classes\${PROJECT_TYPE}" "FriendlyTypeName" "@$INSTDIR\${PROGRAM},-101"
  WriteRegStr SHCTX "Software\Classes\${PROJECT_TYPE}\shell\open\command" "" '"$INSTDIR\${PROGRAM}" "%1"'
  WriteRegStr SHCTX "Software\Classes\.dewarper" "" "${PROJECT_TYPE}"
  WriteRegStr SHCTX "Software\Classes\.dewarper\OpenWithProgids" "${PROJECT_TYPE}" ""
  WriteRegStr SHCTX "Software\Classes\Applications\${PROGRAM}" "FriendlyAppName" "${NAME}"
  WriteRegStr SHCTX "Software\Classes\Applications\${PROGRAM}\shell\open\command" "" '"$INSTDIR\${PROGRAM}" "%1"'
  WriteRegStr SHCTX "Software\Classes\Applications\${PROGRAM}\SupportedTypes" ".dewarper" ""
  WriteRegStr SHCTX "${APPLICATION_KEY}\Capabilities" "ApplicationName" "${NAME}"
  WriteRegStr SHCTX "${APPLICATION_KEY}\Capabilities" "ApplicationDescription" "@$INSTDIR\${PROGRAM},-102"
  WriteRegStr SHCTX "${APPLICATION_KEY}\Capabilities\FileAssociations" ".dewarper" "${PROJECT_TYPE}"
  WriteRegStr SHCTX "Software\RegisteredApplications" "${NAME}" "${APPLICATION_KEY}\Capabilities"

  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  WriteRegStr SHCTX "${UNINSTALL_KEY}" "DisplayName" "${NAME}"
  WriteRegStr SHCTX "${UNINSTALL_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr SHCTX "${UNINSTALL_KEY}" "Publisher" "${PUBLISHER}"
  WriteRegStr SHCTX "${UNINSTALL_KEY}" "DisplayIcon" '"$INSTDIR\${PROGRAM}",0'
  WriteRegStr SHCTX "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr SHCTX "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr SHCTX "${UNINSTALL_KEY}" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD SHCTX "${UNINSTALL_KEY}" "EstimatedSize" $0
  WriteRegDWORD SHCTX "${UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD SHCTX "${UNINSTALL_KEY}" "NoRepair" 1
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
  ${If} $AllUsers == 1
  ${AndIf} $Elevated == ""
    Call RemoveOwnCopy
  ${EndIf}
SectionEnd

Function .onInstSuccess
  ${If} $Update == 1
    Exec '"$INSTDIR\${PROGRAM}"'
  ${EndIf}
FunctionEnd

Function un.onInit
  SetRegView 64
  SetShellVarContext current
  ReadRegStr $0 HKLM "${UNINSTALL_KEY}" "InstallLocation"
  ${If} $0 == $INSTDIR
    SetShellVarContext all
    UserInfo::GetAccountType
    Pop $0
    ${If} $0 != "Admin"
      StrCpy $0 ""
      ${If} ${Silent}
        StrCpy $0 "/S"
      ${EndIf}
      ExecShell "runas" "$INSTDIR\uninstall.exe" "$0"
      Quit
    ${EndIf}
  ${EndIf}
FunctionEnd

Section Uninstall
  Call un.WaitForPrograms
  Delete "$SMPROGRAMS\${NAME}.lnk"
  ReadRegStr $0 SHCTX "Software\Classes\.dewarper" ""
  ${If} $0 == "${PROJECT_TYPE}"
    DeleteRegValue SHCTX "Software\Classes\.dewarper" ""
  ${EndIf}
  DeleteRegValue SHCTX "Software\Classes\.dewarper\OpenWithProgids" "${PROJECT_TYPE}"
  DeleteRegKey /ifempty SHCTX "Software\Classes\.dewarper\OpenWithProgids"
  DeleteRegKey /ifempty SHCTX "Software\Classes\.dewarper"
  DeleteRegKey SHCTX "Software\Classes\${PROJECT_TYPE}"
  DeleteRegKey SHCTX "Software\Classes\Applications\${PROGRAM}"
  DeleteRegKey HKCU "Software\Classes\AppUserModelId\org.dbmiller.dewarper"
  DeleteRegValue SHCTX "Software\RegisteredApplications" "${NAME}"
  DeleteRegKey SHCTX "${APPLICATION_KEY}\Capabilities"
  DeleteRegKey /ifempty SHCTX "${APPLICATION_KEY}"
  DeleteRegKey SHCTX "${UNINSTALL_KEY}"
  ${If} ${FileExists} "$INSTDIR\${LIST}"
    ${LineFind} "$INSTDIR\${LIST}" "/NUL" "1:-1" un.RemoveListed
  ${EndIf}
  Delete "$INSTDIR\${LIST}"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'
SectionEnd
