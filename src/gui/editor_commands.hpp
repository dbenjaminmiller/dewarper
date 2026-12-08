#pragma once
#include <wx/defs.h>
namespace dewarper::gui::command {
constexpr int kExport = wxID_HIGHEST + 1;
constexpr int kRestore = wxID_HIGHEST + 2;
constexpr int kWorkerProgress = wxID_HIGHEST + 3;
constexpr int kWorkerFinished = wxID_HIGHEST + 4;
constexpr int kAddImages = wxID_HIGHEST + 5;
constexpr int kExportAll = wxID_HIGHEST + 6;
constexpr int kRemoveImage = wxID_HIGHEST + 7;
constexpr int kUndo = wxID_HIGHEST + 8;
constexpr int kRedo = wxID_HIGHEST + 9;
constexpr int kShowIntro = wxID_HIGHEST + 10;
constexpr int kWindowZoom = wxID_HIGHEST + 11;
constexpr int kBringToFront = wxID_HIGHEST + 12;
constexpr int kWorkerThumbnail = wxID_HIGHEST + 13;
constexpr int kCloseIntro = wxID_HIGHEST + 14;
constexpr int kOpenDocuments = wxID_HIGHEST + 15;
constexpr int kCropPreviewFinished = wxID_HIGHEST + 16;
constexpr int kNewProject = wxID_HIGHEST + 17;
constexpr int kEditControls = wxID_HIGHEST + 18;
constexpr int kShowWarnings = wxID_HIGHEST + 19;
constexpr int kRecentMenu = wxID_HIGHEST + 20;
constexpr int kClearRecent = wxID_HIGHEST + 21;
constexpr int kShowExports = wxID_HIGHEST + 22;
#ifdef __WXOSX__
constexpr int kFullScreen = wxID_HIGHEST + 23;
#endif
constexpr int kAddHorizontalGuide = wxID_HIGHEST + 24;
constexpr int kAddVerticalGuide = wxID_HIGHEST + 25;
constexpr int kAddGuidePoint = wxID_HIGHEST + 29;
constexpr int kAddRectangle = wxID_HIGHEST + 50;
constexpr int kRemoveRectangle = wxID_HIGHEST + 51;
constexpr int kResetCorner = wxID_HIGHEST + 52;
constexpr int kResetGuide = wxID_HIGHEST + 53;
constexpr int kAddFold = wxID_HIGHEST + 70;
constexpr int kRemoveFold = wxID_HIGHEST + 71;
constexpr int kResetFold = wxID_HIGHEST + 72;
constexpr int kPageFoldsFound = wxID_HIGHEST + 73;
constexpr int kAddFoldPoint = wxID_HIGHEST + 74;
constexpr int kRemoveFoldPoint = wxID_HIGHEST + 75;
constexpr int kStraightenFold = wxID_HIGHEST + 76;
constexpr int kSplitPages = wxID_HIGHEST + 77;
constexpr int kDisplayRendered = wxID_HIGHEST + 80;
constexpr int kEditingPreviewFinished = wxID_HIGHEST + 81;
constexpr int kPageEdited = wxID_HIGHEST + 82;
constexpr int kTaskEnded = wxID_HIGHEST + 26;
constexpr int kTaskPreview = wxID_HIGHEST + 27;
constexpr int kShowTasks = wxID_HIGHEST + 28;
constexpr int kSelectedTask = 10;
constexpr int kUrgentTask = 100;
constexpr int kRecentFirst = wxID_HIGHEST + 30;
constexpr int kRecentLimit = 9;
constexpr int kCorrectAndPreview = wxID_HIGHEST + 40;
constexpr int kCopySettings = wxID_HIGHEST + 42;
constexpr int kRotateLeft = wxID_HIGHEST + 43;
constexpr int kRotateRight = wxID_HIGHEST + 44;
constexpr int kCustomCrop = wxID_HIGHEST + 45;
constexpr int kResetCrop = wxID_HIGHEST + 60;
constexpr int kTogglePage = wxID_HIGHEST + 46;
constexpr int kPauseQueue = wxID_HIGHEST + 47;
constexpr int kQueueCorrections = wxID_HIGHEST + 48;
constexpr int kSettingsCopied = wxID_HIGHEST + 49;
constexpr int kCorrectAgain = wxID_HIGHEST + 100;
constexpr int kCorrectionsMenu = wxID_HIGHEST + 102;
constexpr int kMenuAddControlPoint = wxID_HIGHEST + 103;
constexpr int kMenuAddGuidePoint = wxID_HIGHEST + 104;
constexpr int kMenuAddHorizontalGuide = wxID_HIGHEST + 105;
constexpr int kMenuAddVerticalGuide = wxID_HIGHEST + 106;
constexpr int kMenuStraightenGuide = wxID_HIGHEST + 107;
constexpr int kMenuResetGuide = wxID_HIGHEST + 108;
constexpr int kMenuRemoveGuide = wxID_HIGHEST + 109;
constexpr int kMenuDeletePoint = wxID_HIGHEST + 110;
constexpr int kMenuResetCorner = wxID_HIGHEST + 111;
constexpr int kMenuAddRectangle = wxID_HIGHEST + 112;
constexpr int kMenuRemoveRectangle = wxID_HIGHEST + 113;
constexpr int kMenuResetRectangle = wxID_HIGHEST + 114;
constexpr int kMenuResetControlPoints = wxID_HIGHEST + 115;
constexpr int kMenuClearControlPoints = wxID_HIGHEST + 116;
constexpr int kMenuLockStaffPoints = wxID_HIGHEST + 117;
constexpr int kMenuApplyChanges = wxID_HIGHEST + 118;
constexpr int kUiCall = wxID_HIGHEST + 200;
constexpr int kTrimPreviews = wxID_HIGHEST + 201;
#if DEWARPER_UPDATER
constexpr int kCheckForUpdates = wxID_HIGHEST + 120;
#endif
#ifdef __WXGTK__
constexpr int kPlainStockButton = wxID_HIGHEST + 54;
#endif
} // namespace dewarper::gui::command
