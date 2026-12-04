# Save Format Enhancement - Implementation Overview

## Modified File
- [panel_mt_data_app.py](/c:/Users/peaco/OneDrive/Documents/GitHub/mtpy-v2/mtpy/imaging/bokeh_plots/panel_mt_data_app.py)

## Key Changes Summary

### New UI Components
```
Save Section (Sidebar):
├── Save Format Dropdown (NEW)
│   ├── MTH5 (*.h5)         [default]
│   ├── ModEM (*.dat)
│   ├── Occam2D (*.dat)
│   ├── SimPEG 2D
│   └── SimPEG 3D
│
├── Output Filename Input  [updated label]
└── Save Button            [updated label]
```

### Method Implementations

#### 1. Format Selection Handler
- **`_on_save_format_changed()`** (lines 1091-1121)
  - Automatically updates file extension
  - Updates button label dynamically
  - Preserves base filename when switching formats

#### 2. Main Save Dispatcher
- **`_on_save_clicked()`** (lines 1129-1169)
  - Routes to format-specific save method
  - Unified error handling and logging
  - Provides real-time status feedback

#### 3. Format-Specific Handlers
- **`_save_to_mth5()`** (lines 1171-1178)
  - Uses MTCollection for HDF5 storage
  - Preserves all metadata

- **`_save_to_modem()`** (lines 1180-1184)
  - Leverages `MTData.to_modem()` method
  - Applies ModEM-specific formatting

- **`_save_to_occam2d()`** (lines 1186-1190)
  - Leverages `MTData.to_occam2d()` method
  - Applies Occam2D-specific formatting

- **`_save_to_simpeg_2d()`** (lines 1192-1197)
  - Creates SimPEG 2D data object
  - Writes to text format

- **`_save_to_simpeg_3d()`** (lines 1199-1205)
  - Creates SimPEG 3D data object
  - Writes to text format

## File Extension Mapping

| Format | Extension | Notes |
|--------|-----------|-------|
| MTH5 | .h5 | HDF5 binary format |
| ModEM | .dat | ASCII data file |
| Occam2D | .dat | ASCII data file |
| SimPEG 2D | .txt | Text format |
| SimPEG 3D | .txt | Text format |

## User Experience

**Before:** Only save to MTH5 format available
```
Save Button → MTH5 file only
```

**After:** Multiple format options with auto-updating UI
```
1. Select format from dropdown
2. Filename extension auto-updates
3. Button label updates to show format
4. Click Save
5. File saved in selected format
```

## Backwards Compatibility
✅ Fully backward compatible
- Default format is MTH5 (original behavior)
- All existing code paths preserved
- No breaking changes to the API

## Code Quality
- Follows existing code patterns and style
- Clear docstrings for all new methods
- Comprehensive error handling with detailed messages
- Proper resource cleanup
