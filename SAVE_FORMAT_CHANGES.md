# Panel MT Data App - Save Format Enhancement

## Summary
Added support for multiple save formats to the Panel MT Data App. Users can now save loaded MT data in the following formats:
- **MTH5** (`.h5`) - Original HDF5 format
- **ModEM** (`.dat`) - ModEM modeling format
- **Occam2D** (`.dat`) - Occam2D modeling format  
- **SimPEG 2D** - SimPEG 2D data format
- **SimPEG 3D** - SimPEG 3D data format

## Changes Made

### 1. **Module Docstring** (lines 1-60)
   - Updated documentation to list all supported save formats
   - Added "Supported save formats" section

### 2. **UI Widget Initialization** (lines 401-434)
   - **Added `_save_format_widget`**: A `pn.widgets.Select` dropdown to choose save format
     - Options: MTH5, ModEM, Occam2D, SimPEG 2D, SimPEG 3D
     - Connected to `_on_save_format_changed` callback
   - **Updated `_save_filename_widget`**: Changed label from "Output MTH5 filename" to "Output filename"
   - **Updated `_save_button`**: Changed label from "Save to MTH5" to "Save"

### 3. **Format Change Callback** (lines 1091-1121)
   - **New method: `_on_save_format_changed()`**
   - Updates file extension based on selected format
   - Updates button label to reflect selected format
   - Extensions:
     - MTH5 → `.h5`
     - ModEM → `.dat`
     - Occam2D → `.dat`
     - SimPEG 2D → `.txt`
     - SimPEG 3D → `.txt`

### 4. **Main Save Handler** (lines 1129-1169)
   - **Updated `_on_save_clicked()`**:
     - Now reads the selected format from `_save_format_widget`
     - Dispatches to appropriate save method based on format
     - Unified error handling and status messaging

### 5. **Format-Specific Save Methods** (lines 1171-1205)
   - **`_save_to_mth5()`**: Uses MTCollection to save as HDF5
   - **`_save_to_modem()`**: Calls `MTData.to_modem()` method
   - **`_save_to_occam2d()`**: Calls `MTData.to_occam2d()` method
   - **`_save_to_simpeg_2d()`**: Creates SimPEG 2D object and writes data
   - **`_save_to_simpeg_3d()`**: Creates SimPEG 3D object and writes data

### 6. **Sidebar Layout** (lines 1576-1582)
   - Added `_save_format_widget` dropdown above the filename input
   - Maintains clean, intuitive layout

## User Interface Flow

1. User loads MT data using the file selector
2. User selects desired save format from "Save Format" dropdown
3. Filename extension automatically updates to match format
4. User can optionally modify the filename
5. User clicks "Save" button to export data in selected format
6. Status messages provide feedback on success/failure

## Implementation Details

### File Extension Handling
- Extensions are automatically applied based on format selection
- Existing extensions are replaced with the correct one for the selected format
- Handles cases where user doesn't specify an extension

### Error Handling
- All save methods wrapped in try/except with detailed error messages
- Traceback printed to console for debugging
- Status bar shows user-friendly error messages
- Save button re-enabled after save attempt (success or failure)

### Backward Compatibility
- Default format is MTH5 (original behavior)
- Existing MTH5-specific code paths preserved
- All new methods follow established patterns in the codebase

## Methods Called on MTData

The implementation leverages existing methods from `MTData` class:
- `to_modem()` - Converts to ModEM Data object and optionally writes file
- `to_occam2d()` - Converts to Occam2D data object and optionally writes file
- `to_simpeg_2d()` - Creates SimPEG 2D data object
- `to_simpeg_3d()` - Creates SimPEG 3D data object

## Testing Recommendations

1. Load MT data in various formats (EDI, XML, etc.)
2. Test saving to each format
3. Verify file contents in destination software:
   - MTH5 files in HDF5 viewer or MTH5 tools
   - ModEM files in ModEM
   - Occam2D files in Occam2D
   - SimPEG files in SimPEG
4. Test with different directory paths
5. Test with various station counts and data configurations

## Future Enhancements

Potential additions:
- Save format-specific options (e.g., rotation angles for ModEM)
- Batch export to multiple formats
- Preview of data structure before saving
- Export to additional formats (e.g., FLMA, REBOCC)
