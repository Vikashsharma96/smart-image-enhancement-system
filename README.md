# Smart Image Enhancement System

**PixelLab** is a modular image-processing dashboard built with Python and Streamlit. It demonstrates classical enhancement techniques, visual comparison, histogram analysis, and image-difference metrics for a Digital Image Processing project.

## Abstract

Images can suffer from poor illumination, weak contrast, noise, and loss of detail. PixelLab provides an interactive workspace to apply traditional image-enhancement algorithms and observe how they affect an image. Users upload a photo, select a method and parameters, compare the result with the original, inspect intensity histograms, and download a processed copy. Processing is performed in memory; uploaded and exported images are not automatically written to disk.

## Introduction

Digital image enhancement transforms an image to make selected details or intensity relationships more useful for viewing and analysis. There is no single enhancement that is best for every image: a contrast transform may reveal details but also amplify noise, while smoothing can reduce noise but soften edges. This project makes the algorithms and their trade-offs visible through a small, approachable interface.

## Problem Statement

Applying and comparing image-processing algorithms often requires code changes for each image and method. This makes experimentation slower and can hide how parameter settings alter the result. The application brings common algorithms, controls, visual comparisons, and basic analysis into one interactive tool.

## Objectives

- Accept and validate JPG, JPEG, PNG, and BMP images.
- Demonstrate intensity transforms, histogram methods, spatial filters, sharpening, denoising, and edge detection.
- Compare original and enhanced images side by side and with a reveal slider.
- Visualize RGB and grayscale histograms.
- Report processing time, dimensions, MSE, and PSNR, with interpretation guidance.
- Export the result as PNG or JPEG.

## Existing System

Many introductory workflows run one operation from a script or command line at a time. Results may need to be saved and reopened manually, and side-by-side analysis or algorithm explanations may be absent.

## Proposed System

PixelLab combines a Streamlit dashboard with reusable image-processing, metrics, and utility modules. A user selects an uploaded image, chooses an algorithm, adjusts available controls, applies the operation, and reviews the result. Input checks and clear errors protect against malformed images and unsupported settings.

## Technologies Used

| Technology | Role |
|---|---|
| Python | Application and algorithm implementation |
| Streamlit | Interactive dashboard and file upload |
| OpenCV | Image transforms, filters, CLAHE, and Canny |
| NumPy | Image arrays and numerical operations |
| Pillow | Image decoding and export encoding |
| Matplotlib | RGB and grayscale histogram figures |
| scikit-image | MSE and PSNR calculations |

## Algorithms and Mathematical Formulas

Images are represented as 8-bit RGB arrays. OpenCV color conversions are used where an operation is better applied to luminance rather than independently to color channels.

### Linear brightness and contrast

For each pixel intensity \(I\), output \(O = \operatorname{clip}(\alpha I + \beta, 0, 255)\), where \(\alpha\) controls contrast and \(\beta\) controls brightness.

### Negative

\(O = 255 - I\).

### Gamma correction

\(O = 255(I/255)^\gamma\). With this convention, \(\gamma < 1\) brightens and \(\gamma > 1\) darkens.

### Log transformation

\(O = c\log(1+I)\), with \(c = 255/\log(256)\) for 8-bit input.

### Contrast stretching

Selected low and high per-channel percentiles are mapped to 0 and 255; outliers are clipped.

### Histogram equalization

The cumulative distribution function of luminance values remaps pixel intensities to spread occupied levels across a wider range. This implementation operates on luminance in YCrCb to reduce color shifts.

### CLAHE

Contrast Limited Adaptive Histogram Equalization performs local equalization on image tiles while clipping excessive histogram amplification. The implementation applies CLAHE to Lab luminance.

### Spatial filters

- **Gaussian blur:** convolution with a Gaussian-weighted kernel.
- **Median filter:** replaces each pixel with the local neighborhood median; useful for impulse noise.
- **Bilateral filter:** weights nearby pixels by spatial distance and color similarity to smooth while preserving many edges.
- **Non-local means denoising:** averages similar image patches to reduce noise while retaining structure.

### Sharpening

- **High-pass sharpening:** convolves with a center-positive kernel and negative neighbor weights.
- **Laplacian sharpening:** subtracts a scaled second-derivative response from the source.
- **Unsharp mask:** \(O = I + k(I - G_\sigma * I)\), where \(G_\sigma * I\) is a Gaussian-blurred image.

### Edge detection

Canny detection smooths and computes gradients, applies non-maximum suppression, and uses two thresholds with hysteresis to form an edge map.

### Low-light and automatic brightness

Low-light enhancement applies a gamma lift followed by CLAHE on luminance. Automatic brightness correction stretches luminance between the 1st and 99th percentiles.

### Quality metrics

For original \(I\), processed image \(\hat I\), and \(N\) pixel-channel values:

\[
\mathrm{MSE} = \frac{1}{N}\sum_{i=1}^{N}(I_i-\hat I_i)^2,\qquad
\mathrm{PSNR} = 10\log_{10}\left(\frac{255^2}{\mathrm{MSE}}\right).
\]

These are fidelity/difference metrics against the source, not ground-truth restoration or perceptual-quality scores. An intentional edit can therefore increase MSE and lower PSNR.

## System Architecture

```text
Streamlit UI (app.py)
   ├── Enhancement algorithms (enhancement.py)
   ├── Histograms and quality metrics (metrics.py)
   └── Image validation and export (utils.py)
```

## Workflow

1. Upload a supported image; validate the file format and size.
2. Decode it to an RGB uint8 NumPy array.
3. Select an operation and parameters.
4. Apply the operation to the uploaded original and measure elapsed time.
5. Compare the output, inspect histograms/metrics, or download a PNG/JPEG.

## Project Structure

```text
SMART IMAGE ENHANCEMENT SYSTEM/
├── app.py
├── enhancement.py
├── metrics.py
├── utils.py
├── requirements.txt
├── README.md
├── sample_images/
├── output/
└── assets/
```

The sample, output, and assets directories are reserved for optional project materials. The app does not require sample files and does not persist user images to these folders.

## Installation (Windows / VS Code)

Open the project folder in VS Code and select its `.venv` interpreter. From the integrated PowerShell terminal:

```powershell
py --version
python --version
```

Create a virtual environment only if one does not already exist:

```powershell
py -m venv .venv
```

Activate it and install dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell script activation is restricted, use the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Execution

From the project directory:

```powershell
python -m streamlit run app.py
```

Or, without activating `.venv`:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints a local URL (normally `http://localhost:8501`) to open in a browser. Stop the server with `Ctrl+C` in the terminal.

## Deploy to Render

The included `render.yaml` defines a free Python web service and its Streamlit health check.

1. Create a GitHub repository and push this project to it. Do not commit `.venv`, credentials, secrets, or private images; `.gitignore` excludes the local environment and generated output files.
2. Sign in to [Render](https://render.com/) and connect the GitHub account that owns the repository.
3. In the Render dashboard, choose **New → Blueprint**, select the repository, and apply the `render.yaml` blueprint.
4. Wait for the build and deploy to finish. Open the `onrender.com` URL shown for the service.
5. After pushing code changes, Render can redeploy from the connected branch.

The app is accessible to anyone who has its Render URL unless you add an authentication layer. The repository can be private while the app URL remains publicly reachable. Uploaded images are processed in memory and are not saved by the app. Free services may sleep when idle and take a short time to wake up. Keep secrets out of the repository; configure any future secrets in the Render dashboard.

## Results

The dashboard previews the original and processed image, provides a reveal slider, and offers PNG/JPEG downloads. Histograms show RGB channel distributions or grayscale intensity distributions. Quality analysis reports MSE, PSNR, dimensions, and processing time. Results depend on source content and selected parameters; the application does not claim that a higher PSNR always looks better.

## Limitations and Safety

- Input is limited to 50 megapixels to bound memory and processing cost.
- Large-image denoising and bilateral filtering can take noticeably longer.
- Processing is in memory; results are not persisted across app sessions unless downloaded by the user.
- Classic algorithms do not infer missing scene information and may introduce artifacts.

## Future Scope

- Add a batch-processing queue and optional local output persistence.
- Add perceptual quality measures and reference-image evaluation.
- Add optional deep-learning restoration with model/license documentation.
- Add more color-space tools, parameter presets, and automated tests.
- Add deployment profiles and accessibility/usability testing.

## Conclusion

PixelLab provides a working, modular demonstration of widely used digital image-enhancement operations. Its interactive controls, comparison view, histograms, and metric explanations support both experimentation and classroom demonstration while keeping the underlying algorithms understandable.
