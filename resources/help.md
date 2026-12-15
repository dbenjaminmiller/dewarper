# Basic operation

Dewarper takes photographs of pieces of paper and uses their content to flatten them. Dewarper was mainly designed to work with sheet music, but works (to some extent) with text as well. Most pages should dewarp automatically, but some may require adjustment. Once the pages are dewarped and cropped to your liking, you can export the dewarped versions. After exporting, you can use another program to post-process the images for your intended use.

# Image management

You can add images using the "Add Images…" button. Images in the project are listed in the "Project Images" pane in alphabetical order. Right-clicking on an image shows a menu you can use to perform various actions: revealing the image's location in your file browser, exporting a copy, re-applying your selected corrections, rotating the image, disabling the image or removing it from the project altogether. If an image is no longer available, you will be asked whether to locate it or skip it in the project.

# Parameters

In the three tabs of the "Parameters" pane, you can set parameters for the image to be processed. By default, the settings in your application-level settings are used. Settings can be copied to other images in the project using the "Copy Settings To…" button.

## Import

You can choose page configuration (whether the image has one page or two pages; detection is automatic), correction type (full; perspective only, for a flat page; or none, keeping the image as it is), content type (music or non-music), crinkle handling (whether local relief is applied to correct for crinkled or water-damaged paper) and input image orientation. The maximum analysis dimension is also set here, which is how large the copy of the image used to study page shape is; higher values should produce more accurate results, but result in processing taking more time and memory. Changing import parameters overrides any manual changes you have made to control points.

## Crop

You can choose how to crop images. The modes are as follows:

* None: No crop.
* Auto (Tight): Try to crop to the page size, preferring a slightly tighter crop to avoid non-page content.
* Auto (Loose): Try to crop to the page size, preferring a slightly looser crop that might include non-page content.
* Auto (Content Box): Try to crop to the detected printed content on the page.
* Custom: Set your own box.

The "Margin" setting can be used to make the crop looser (by adding a positive margin) or tighter (by adding a negative margin).

The "Background" setting allows you to choose what background to use outside of the selected image area (e.g., in the margins, or where the image data no longer exist), if applicable, with the following options:

* As Photographed: Use the remaining parts of the photograph, if available, with white pixels being used otherwise.
* Transparent: Use a transparent background.
* Paper Color: Use a synthesized continuation of the paper color and texture. Output may be unusual in some cases.
* White: Use a white background.
* Custom Color: Use your own custom background color.

## Export

You can choose how to export images. You can rotate the output (separate from rotating at the import stage), change the overall scale from the default, set a new height ratio (in case the image was stretched or squished) and set a custom output width in absolute pixel values if desired. In this tab, you will also find options for where files go, whether files are exported despite warnings and whether existing files are overwritten.

# Edit Control Points

In "Edit Control Points" mode, you can edit the points used for dewarping the page. Here, you can adjust detected page folds, the splits between pairs of pages, vertical/horizontal guides, staff-line control points and perspective rectangles. In most cases, you will not want to edit the detected staff-line control points, which is why they are locked by default. Usually, the most effective way to fix an image which has a poor automatic output is by editing the perspective rectangle. A perspective rectangle can be placed anywhere in the image, and is used to point out a notionally rectangular object on the page (with music staves often being a useful guide). Besides moving its corners, you can drag on the edges of a perspective rectangle to control distortion on its sides.
