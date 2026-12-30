# Colour Blindness Simulator

A Python web app built with **Gradio**, **NumPy**, and **Pillow** that simulates three types of colour vision deficiency (**Protanopia**, **Deuteranopia**, and **Tritanopia**) and uses **Linear Algebra** to explain *why* certain colours become indistinguishable.

---

## Project Structure

- `transforms.py` — All mathematical calculations (sRGB/linear conversions, LMS projections, `T = A⁻¹ P A`, SVD Rank-Nullity analysis, confusion pairs, and vectorised image processing).
- `app.py` — The Gradio web interface only.
- `test_transforms.py` — Unit tests for the linear algebra properties and image edge cases.
- `requirements.txt` — Python dependencies.
- `render.yaml` / `Procfile` — Deployment configuration for Render and Railway.
- `README.md` — Project overview, maths explanation, and limitations.

---

## Deploying to Render or Railway

`app.py` reads the `PORT` environment variable automatically and binds to `0.0.0.0` when hosted.

- **Render:** Push this repo to GitHub, open [Render](https://render.com) → **New** → **Blueprint** (or **Web Service**), select the repo, and Render will use `render.yaml` automatically (`pip install -r requirements.txt` and `python app.py`).
- **Railway:** Push this repo to GitHub, open [Railway](https://railway.com) → **New Project** → **Deploy from GitHub repo**, select the repo, and Railway will detect `Procfile` and `requirements.txt` automatically.

---

## How to Run

1. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the tests:**
   ```bash
   python -m unittest test_transforms.py -v
   ```

3. **Start the web app:**
   ```bash
   python app.py
   ```
   Open the local URL printed in the terminal (usually `http://127.0.0.1:7860`).

---

## The Maths in Simple English

### 1. sRGB to Linear RGB
Pixel values saved in image files are compressed (gamma-encoded) using the sRGB curve so dark shades keep extra detail. Light adds together linearly, not along a curve, so we first scale pixels from `0–255` to `0–1` and undo the sRGB curve to get **linear RGB**.

### 2. Moving into LMS Cone Space (`A`)
Human eyes detect colour with three types of cone cells:
- **L** (long wavelength — mostly red),
- **M** (medium wavelength — mostly green),
- **S** (short wavelength — mostly blue).

Multiplying a linear RGB colour by the 3×3 matrix `A` converts it into LMS cone responses.

### 3. Losing One Cone (`P`)
Colour vision deficiency is modelled as a **projection** matrix `P` in LMS space that replaces the missing cone's response using the remaining two cones:
- **Protanopia** drops **L** (first column is zero).
- **Deuteranopia** drops **M** (second column is zero).
- **Tritanopia** drops **S** (third column is zero).

Each `P` is idempotent (`P² = P`): projecting an already-projected colour does not change it.

### 4. Change of Basis Back to RGB (`T = A⁻¹ P A`)
To apply the LMS projection directly to linear RGB pixels, we combine the three steps into one 3×3 matrix:

$$T = A^{-1} P A$$

Read from right to left: convert RGB to LMS (`A`), project away the missing cone (`P`), then convert back to RGB (`A⁻¹`). Because `P² = P`, we also get `T² = T`.

After multiplying every pixel (vectorised in NumPy with no pixel loops), values are clipped to `[0, 1]` and converted back to sRGB for display.

### 5. SVD and the Rank-Nullity Theorem
Using Singular Value Decomposition (`np.linalg.svd`) with tolerance `1e-10`, we find:
- **Rank = 2:** The range (column space) of `T` is a 2D plane inside 3D RGB space.
- **Nullity = 1:** The null space (kernel) of `T` is a 1D line spanned by a single unit vector `n` where `T n ≈ 0`.
- **Rank-Nullity Theorem:**

$$\text{rank}(T) + \text{nullity}(T) = 2 + 1 = 3$$

The dimensions kept plus the dimensions lost always equal the 3 original RGB channels.

### 6. Confusion Pairs
If we start at mid-grey `c = [0.5, 0.5, 0.5]` and move along the null vector `n` by a step `t` (keeping every value inside `[0, 1]`), we get a second colour `c + t·n`. By linearity:

$$T(c + t\,n) = T c + t\,(T n) = T c + 0 = T c$$

So the two colours look clearly different originally, yet collapse to the exact same colour after applying `T`.

---

## Limitations

- **Approximation:** This linear projection model is a simplified approximation of human colour perception—especially for **tritanopia**, which is harder to capture accurately with a single 3×3 matrix.
- **Clipping is not linear:** Projecting valid RGB colours can produce values below `0` or above `1`. Clipping them back into `[0, 1]` breaks strict linearity for saturated colours near the edges of the sRGB gamut.
- **Not a medical diagnosis tool:** This app is an educational linear algebra project and must not be used to diagnose or assess colour vision deficiency.
