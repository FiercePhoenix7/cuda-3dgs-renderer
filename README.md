# 3DGS Renderer Built from Scratch (C++/CUDA)
This repository contains a custom, high-performance 3D Gaussian Splatting rasterizer built entirely from scratch. This engine is fundamentally a learning project. I built it primarily to gain a deeper understanding of GPU programming, CUDA memory management and the raw mathematics of 3D projection.

Here is a breakdown of how this engine is built along with the insights I gained during the making of this project.

This documentation is divided into two core sections, detailing both the theoretical foundation and the hardware-level execution required to render millions of splats in real-time:
1. **The Mathematics of 3D Graphics and Guassian Splatting:** A deep dive into the mathematical intricacies of the graphics pipeline, from projecting 3D Covariance matrices using jacobian approximations to the exponential falloff functions that drive alpha-blending.
2. **Systems & CUDA Implementation:** An exploration of the CUDA implementation covering kernel optimization, memory coalescing (AoS to SoA conversion), zero copy OpenGL/CUDA interoperability, and massively parallel tile-based Radix sorting.

## The MATH
### Anatomy of a Gaussian
Unlike traditional 3D meshes that use vertices and polygons, a 3DGS scene is composed of millions of dense point clouds. By parsing the exported `.ply` file, we extract the following properties for each individual gaussian:
* **Position (x, y, z):** The world-space coordinates of the gaussian's center ($\mu$).
* **Base Colour (0th-Order Spherical Harmonics):** This must be converted from SH coefficients into standard RGB values.
* **View-Dependent Lighting (Higher-Order Spherical Harmonics):** An array of 45 additional SH coefficients (`f_rest`) that calculate specular reflections and lighting changes based on the camera's specific viewing angle.
* **Opacity ($\alpha$):** It is stored as an inverse sigmoid value and requires a sigmoid activation function to map it to a valid $0$ to $1$ range.
* **Scale ($s_x, s_y, s_z$):** The size of the splat along its local axes. It is stored logarithmically and requires an exponential activation function ($e^s$) to enforce positive scaling.
* **Rotation ($q$):** A 4D quaternion defining the splat's 3D orientation.

### Overview of the Math
Before diving into the exact equations, it is helpful to understand the high-level rendering pipeline. The 3DGS forward pass fundamentally consists of four steps:
1. **3D Covariance Construction:** First, using the scale and rotation properties parsed from the .ply file, we construct a 3D Covariance Matrix for each gaussian. This matrix defines the exact volume and orientation of the splat in 3D space.
2. **2D Projection (Squashing the Blob):** To figure out how this 3D volume looks on a flat monitor we use an affine approximation of the perspective projection. By combining the camera's view matrix with a jacobian matrix, we project the 3D covariance into a flat 2D covariance matrix. This instantly gives us the shape and orientation of the 2D ellipse to draw on the screen.
3. **Depth Sorting:** Because gaussians are semi-transparent, they must be rendered in strict front-to-back order to blend correctly. We calculate the depth of each splat relative to the camera and sort them efficiently using a massively parallel radix sort on the GPU.
4. **Rasterization and Alpha Blending:** The final colour of the screen pixel is computed by accumulating the contributions of all overlapping gaussians through alpha compositing.

### The Camera Pipeline
In 3D computer graphics, the camera mathematically defines how the 3D scene is captured and projected onto a 2D screen. Its properties are divided into two distinct categories:

**View Properties (Position & Orientation)**
* **Position:** The location of the camera in 3D world space $(x, y, z)$.
* **Front Vector:** A normalized directional vector indicating exactly where the camera lens is pointing.
* **Up Vector:** A directional vector defining which way is "top".

**Projection Properties (The Lens)**
* **Field of View (FOV):** The observable viewing angle (typically vertical).
* **Aspect Ratio** 
* **Near and Far Planes:** The strict depth boundaries of the camera's vision. Any geometry closer than the near plane or further than the far plane is mathematically clipped and discarded to optimize rendering performance.

To draw a 3D scene on a flat 2D monitor, every point must pass through a strict mathematical pipeline:
* **The View Matrix ($W$):** Constructed using the camera's position, front, and up vectors. Multiplying a world-space point by the view matrix transforms it into **camera space** (its coordinate relative to the camera lens).
* **The Projection Matrix ($P$):** Constructed using the FOV, aspect ratio, and the near/far planes. It defines the camera's lens. Multiplying by this matrix transforms the point into **clip space**, preparing it for perspective distortion.
[This video](https://youtu.be/k_L6edKHKfA?si=ts9cfGkrCbQhAaLC) provides an excellent visual explanation of how the projection matrix is derived and why it works.

The initial transformation equation is:
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}x_{\text{clip}}&space;=&space;P&space;\cdot&space;W&space;\cdot&space;x_{\text{world}}">
    <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}x_{\text{clip}}&space;=&space;P&space;\cdot&space;W&space;\cdot&space;x_{\text{world}}">
    <img alt="Clip Coordinate Equation" src="https://latex.codecogs.com/svg.image?\color{Black}x_{\text{clip}}&space;=&space;P&space;\cdot&space;W&space;\cdot&space;x_{\text{world}}">
  </picture>
</p>

To find the exact pixel on the screen ($x_{\text{screen}}$), the pipeline completes two final steps:
1. **Perspective Divide:** The $x$, $y$, and $z$ components of the clip space coordinate are divided by its $w$ component (depth). This step is what actually causes objects further away to appear smaller, outputting **Normalized Device Coordinates (NDC)**.
2. **Viewport Transform:** Finally, the NDC values (which range from -1.0 to 1.0) are linearly mapped to the actual pixel dimensions of the user's screen.


### 3D Covariance Matrix ($\Sigma_{3D}$)

This is the mathematical blueprint for the shape, tilt, and spread of the 3D blob.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}\Sigma_{3D}=R\cdot%20S\cdot%20S^T\cdot%20R^T">
    <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}\Sigma_{3D}=R\cdot%20S\cdot%20S^T\cdot%20R^T">
    <img alt="Sigma 3D Equation" src="https://latex.codecogs.com/svg.image?\color{Black}\Sigma_{3D}=R\cdot%20S\cdot%20S^T\cdot%20R^T">
  </picture>
</p>

where $R$ is the rotation matrix derived from the normalized quaternion:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}R=\begin{bmatrix}1-2(q_y^2%2Bq_z^2)&2(q_xq_y-q_wq_z)&2(q_xq_z%2Bq_wq_y)\\2(q_xq_y%2Bq_wq_z)&1-2(q_x^2%2Bq_z^2)&2(q_yq_z-q_wq_x)\\2(q_xq_z-q_wq_y)&2(q_yq_z%2Bq_wq_x)&1-2(q_x^2%2Bq_y^2)\end{bmatrix}">
    <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}R=\begin{bmatrix}1-2(q_y^2%2Bq_z^2)&2(q_xq_y-q_wq_z)&2(q_xq_z%2Bq_wq_y)\\2(q_xq_y%2Bq_wq_z)&1-2(q_x^2%2Bq_z^2)&2(q_yq_z-q_wq_x)\\2(q_xq_z-q_wq_y)&2(q_yq_z%2Bq_wq_x)&1-2(q_x^2%2Bq_y^2)\end{bmatrix}">
    <img alt="Rotation Matrix Equation" src="https://latex.codecogs.com/svg.image?\color{Black}R=\begin{bmatrix}1-2(q_y^2%2Bq_z^2)&2(q_xq_y-q_wq_z)&2(q_xq_z%2Bq_wq_y)\\2(q_xq_y%2Bq_wq_z)&1-2(q_x^2%2Bq_z^2)&2(q_yq_z-q_wq_x)\\2(q_xq_z-q_wq_y)&2(q_yq_z%2Bq_wq_x)&1-2(q_x^2%2Bq_y^2)\end{bmatrix}">
  </picture>
</p>

and $S$ is the diagonal scaling matrix built using the activated scales ($e^{s_{raw}}$):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}S=\begin{bmatrix}s_x&0&0\\0&s_y&0\\0&0&s_z\end{bmatrix}">
    <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}S=\begin{bmatrix}s_x&0&0\\0&s_y&0\\0&0&s_z\end{bmatrix}">
    <img alt="Scaling Matrix Equation" src="https://latex.codecogs.com/svg.image?\color{Black}S=\begin{bmatrix}s_x&0&0\\0&s_y&0\\0&0&s_z\end{bmatrix}">
  </picture>
</p>

 ### 2D Covariance Matrix ($\Sigma'_{2D}$)
Now we have to mathematically "squash" the 3D ellipsoid into a flat 2D ellipse on the screen. Because standard perspective projection is non-linear we cannot project the covariance directly. 

Instead, we approximate the flattening process using the jacobian matrix ($J$). By multiplying the 3D covariance by the jacobian and the camera's viewing transformation, we instantly get the 2D covariance matrix ($\Sigma'_{2D}$):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}\Sigma'_{2D}=J\cdot%20W\cdot%20\Sigma_{3D}\cdot%20W^T\cdot%20J^T">
    <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}\Sigma'_{2D}=J\cdot%20W\cdot%20\Sigma_{3D}\cdot%20W^T\cdot%20J^T">
    <img alt="2D Covariance Equation" src="https://latex.codecogs.com/svg.image?\color{Black}\Sigma'_{2D}=J\cdot%20W\cdot%20\Sigma_{3D}\cdot%20W^T\cdot%20J^T">
  </picture>
</p>

*Note: In this equation, $W$ represents only the $3 \times 3$ **rotation component** of the view matrix, because translation alters a gaussian's position, but not its shape/variance.*

The Jacobian matrix ($J$) is evaluated at the camera-space center of the gaussian ($t_x, t_y, t_z$) and comes out to be :

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}J=\begin{bmatrix}\frac{f_x}{t_z}%260%26-\frac{f_x\cdot%20t_x}{t_z^2}\\0%26\frac{f_y}{t_z}%26-\frac{f_y\cdot%20t_y}{t_z^2}\end{bmatrix}">
    <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}J=\begin{bmatrix}\frac{f_x}{t_z}%260%26-\frac{f_x\cdot%20t_x}{t_z^2}\\0%26\frac{f_y}{t_z}%26-\frac{f_y\cdot%20t_y}{t_z^2}\end{bmatrix}">
    <img alt="Jacobian Matrix Equation" src="https://latex.codecogs.com/svg.image?\color{Black}J=\begin{bmatrix}\frac{f_x}{t_z}%260%26-\frac{f_x\cdot%20t_x}{t_z^2}\\0%26\frac{f_y}{t_z}%26-\frac{f_y\cdot%20t_y}{t_z^2}\end{bmatrix}">
  </picture>
</p>

### Alpha Blending
Once we get the 2D covariance matrix for each gaussian, we sort them from front to back. Then, for each pixel we evaluate the gaussian exponential falloff ($power$) to calculate how opaque a splat is at that specefic pixel after which we blend the overlapping splats using front to back alpha compositing.

The mathematical formula for the final pixel colour $C$ is:
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}C=\sum_{i=1}^{N}c_i\alpha_iT_i\quad\text{where}\quad%20T_i=\prod_{j=1}^{i-1}(1-\alpha_j)">
    <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}C=\sum_{i=1}^{N}c_i\alpha_iT_i\quad\text{where}\quad%20T_i=\prod_{j=1}^{i-1}(1-\alpha_j)">
    <img alt="Alpha Blending Equation" src="https://latex.codecogs.com/svg.image?\color{Black}C=\sum_{i=1}^{N}c_i\alpha_iT_i\quad\text{where}\quad%20T_i=\prod_{j=1}^{i-1}(1-\alpha_j)">
  </picture>
</p>

Where :

* $c_i$: The base RGB colour of the current gaussian splat (as of now). Later, when we take into account higher SH coefficients, then
  $c_i =$ SH_eval(coeffs, view_direction).

* $\alpha_i$ : The final opacity of the splat at this exact pixel (calculated by multiplying the splat's base opacity by $e^{-\text{power}}$ gaussian falloff).

  $power$ here is obtained using the formula :

  <p align="center">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}p=-\frac{1}{2}\Delta%20v^T\cdot(\Sigma'_{2D})^{-1}\cdot\Delta%20v">
      <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}p=-\frac{1}{2}\Delta%20v^T\cdot(\Sigma'_{2D})^{-1}\cdot\Delta%20v">
      <img alt="Gaussian Power Calculation" src="https://latex.codecogs.com/svg.image?\color{Black}p=-\frac{1}{2}\Delta%20v^T\cdot(\Sigma'_{2D})^{-1}\cdot\Delta%20v">
    </picture>
  </p>

  Where $\Delta v$ is the 2D vector $[\Delta x, \Delta y]$ representing the distance from the pixel to the splat's center.

* $T_i$ : The Transmittance. This represents how much "light" has successfully passed through all the splats currently in front of this one.

## The Implimentation
The pipeline is divided into four stages:

1. **Preprocessing & Culling:** In this initial pass, each gaussian is projected from 3D world space into 2D screen space. We then perform frustum culling to discard off-screen splats. For the surviving gaussians, we compute a 2D bounding box to determine exactly how many $16 \times 16$ pixel tiles each splat overlaps.

2. **Key Generation:** Because a single gaussian can span multiple screen tiles, its reference must be duplicated for each tile it touches. We generate a unique 64-bit sorting key for every intersection. This key packs the tile ID into the high bits and the bitcasted floating-point depth into the low bits, ensuring strict front-to-back ordering within each specific tile.

3. **Sorting:** We now sort these keys in ascending order using GPU radix sort. Because of how our 64-bit keys are structured, this single sorting pass groups all gaussians into their respective screen tiles while simultaneously ordering them from closest to furthest away.

4. **Rasterization & Alpha Blending:** The screen is divided into a grid, and CUDA thread blocks are dispatched to each tile with each thread handling one pixel. Each thread then calculates the exponential falloff for its assigned pixel and performs front-to-back alpha compositing. The kernel tracks transmittance ($T_i$) to instantly halt computation once a pixel becomes fully opaque.

### Preprocessing & Culling
This initial stage is executed by the [`preProcess`](https://link_to_code) kernel, where each thread is assigned a single 3D gaussian.

First, we read the world space coordinates of the gaussian into [`world_pos`](https://link_to_code). This is converted into camera space coordinates [`camera_pos`](https://link_to_code) by multiplying it with the view matrix.

- **Near plane culling:** 

  If the `camera_pos.z` is behind the camera's near plane, the thread instantly exits. This prevents the mathematical "jacobian singularity" where projecting a point exactly on the camera lens results in a division by zero. For the surviving gaussians, we save the depth to global memory to be used later for key generation.

  Next, we compute the 3D covariance ($\Sigma_{3D}$) from the rotation and scale, which is then projected into the 2D covariance matrix ($\Sigma'_{2D}$) using the jacobian approximation.


- **Computing the Bounds**

  This is carried out by the [`computeSplatBounds`](https://link_to_code) function. Along with computing the bounding radius, this function also pre-computes the inverse (the conic matrix) which is later stored in global memory. This prevents the threads from having to invert $\Sigma'_{2D}$ on the fly for every pixel during rasterization.

  To find the bounding box, we determine the maximum extent of the Gaussian. `float3 cov_2D` stores the three unique entries of our symmetric $2 \times 2$ covariance matrix:
  <p align="center">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}\Sigma'_{2D}=\begin{bmatrix}\mathtt{cov\_2D.x}&\mathtt{cov\_2D.z}\\\mathtt{cov\_2D.z}&\mathtt{cov\_2D.y}\end{bmatrix}">
      <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}\Sigma'_{2D}=\begin{bmatrix}\mathtt{cov\_2D.x}&\mathtt{cov\_2D.z}\\\mathtt{cov\_2D.z}&\mathtt{cov\_2D.y}\end{bmatrix}">
      <img alt="2D Covariance Matrix with Code Variables" src="https://latex.codecogs.com/svg.image?\color{Black}\Sigma'_{2D}=\begin{bmatrix}\mathtt{cov\_2D.x}&\mathtt{cov\_2D.z}\\\mathtt{cov\_2D.z}&\mathtt{cov\_2D.y}\end{bmatrix}">
    </picture>
  </p>

  The covariance ellipse has principal axes whose lengths are defined by the square roots of its eigenvalues ($\sigma_1 = \sqrt{\lambda_1}$ and $\sigma_2 = \sqrt{\lambda_2}$). Thus, the eigenvalues are the variances, and their square roots are the standard deviations along the principal directions.

  For any $2 \times 2$ matrix, the eigenvalues satisfy the characteristic equation:
  <p align="center">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}\lambda^2%20-%20\text{tr}(A)\lambda%20+%20\det(A)%20=%200.">
      <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}\lambda^2%20-%20\text{tr}(A)\lambda%20+%20\det(A)%20=%200.">
      <img alt="Characteristic Equation of Matrix A" src="https://latex.codecogs.com/svg.image?\color{Black}\lambda^2%20-%20\text{tr}(A)\lambda%20+%20\det(A)%20=%200.">
    </picture>
  </p>

  Using the quadratic formula, we extract the maximum eigenvalue ($\lambda_{max}$) using the trace and determinant:
  <p align="center">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}\lambda%20=%20\frac{\text{tr}%20\pm%20\sqrt{\text{tr}^2%20-%204\det}}{2}.">
      <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}\lambda%20=%20\frac{\text{tr}%20\pm%20\sqrt{\text{tr}^2%20-%204\det}}{2}.">
      <img alt="Eigenvalue Quadratic Formula" src="https://latex.codecogs.com/svg.image?\color{Black}\lambda%20=%20\frac{\text{tr}%20\pm%20\sqrt{\text{tr}^2%20-%204\det}}{2}.">
    </picture>
  </p>

  A mathematical gaussian extends infinitely, but ~99.7% of its mass lies within three standard deviations. Therefore, we establish a finite bounding radius of $3 \times \sqrt{\lambda_{max}}$.

- **Tile Culling:** 

  Using this radius and the projected 2D center, we calculate an exact pixel bounding box. If this bounding box falls completely outside the physical screen resolution, the Gaussian is assigned 0 intersecting tiles and is cleanly discarded before the sorting phase begins.

<!-- ### Preprocessing & Culling
This initial stage is executed by the [`preProcess`](https://link_to_code) kernel, where each thread is assigned a single 3D gaussian. First we read the world space coordinates of the gaussian into [`world_pos`](https://link_to_code) which is then converted into camera space coordinates by mutiplying with the view matrix and then stored in [`camera_pos`](https://link_to_code). We also save the depth of the gaussian from the camera globally to be used later for key generation.

Next we compute $\Sigma_{3D}$ from rotation and scale using which $\Sigma'_{2D}$ is calculated. 

#### Computing bounds
This is carried out by the [`computeSplatBounds`](https://link_to_code) function. Along with computing the bounding radius, this function also pre-computes the inverse (the conic matrix) which is later stored in global memory. This prevents the threads from having to invert $\Sigma'_{2D}$ on the fly for every pixel during rasterization.

The covariance ellipse has principal axes whose lengths are $\sigma_1 = \sqrt{\lambda_1}$ and $\sigma_2 = \sqrt{\lambda_2}$ ($\lambda_1$ and $\lambda_2$ are the eigen values). So the eigenvalues are the variances, while their square roots are the standard deviations along the principal directions.

Now, a gaussian extends infinitely, but most of its mass lies within a few standard deviations. So using `radius` = $3\sigma$ gives an excellent finite approximation.


`float3 cov_2D` stores the three unique entries of the symmetric covariance matrix :
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}\Sigma'_{2D}=\begin{bmatrix}\mathtt{cov\_2D.x}&\mathtt{cov\_2D.z}\\\mathtt{cov\_2D.z}&\mathtt{cov\_2D.y}\end{bmatrix}">
    <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}\Sigma'_{2D}=\begin{bmatrix}\mathtt{cov\_2D.x}&\mathtt{cov\_2D.z}\\\mathtt{cov\_2D.z}&\mathtt{cov\_2D.y}\end{bmatrix}">
    <img alt="2D Covariance Matrix with Code Variables" src="https://latex.codecogs.com/svg.image?\color{Black}\Sigma'_{2D}=\begin{bmatrix}\mathtt{cov\_2D.x}&\mathtt{cov\_2D.z}\\\mathtt{cov\_2D.z}&\mathtt{cov\_2D.y}\end{bmatrix}">
  </picture>
</p>

We then compute the trace and determinant. Now, for any $2 \times 2$ matrix, the eigenvalues satisfy

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}\lambda^2%20-%20\text{tr}(A)\lambda%20+%20\det(A)%20=%200.">
    <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}\lambda^2%20-%20\text{tr}(A)\lambda%20+%20\det(A)%20=%200.">
    <img alt="Characteristic Equation of Matrix A" src="https://latex.codecogs.com/svg.image?\color{Black}\lambda^2%20-%20\text{tr}(A)\lambda%20+%20\det(A)%20=%200.">
  </picture>
</p>

So, we can find lambda using :
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.image?\color{White}\lambda%20=%20\frac{\text{tr}%20\pm%20\sqrt{\text{tr}^2%20-%204\det}}{2}.">
    <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.image?\color{Black}\lambda%20=%20\frac{\text{tr}%20\pm%20\sqrt{\text{tr}^2%20-%204\det}}{2}.">
    <img alt="Eigenvalue Quadratic Formula" src="https://latex.codecogs.com/svg.image?\color{Black}\lambda%20=%20\frac{\text{tr}%20\pm%20\sqrt{\text{tr}^2%20-%204\det}}{2}.">
  </picture>
</p> -->


## Optimizations
### Zero-Copy OpenGL/CUDA Interoperability
Usually, a rendered frame is sent from the GPU back to the CPU, and then the CPU hands it to OpenGL to display. This frequent data transfer decreases framerates. This renderer bypasses the CPU entirely using CUDA-OpenGL interoperability.

* An empty OpenGL texture ([`screen_texture`](https://youtu.be/k_L6edKHKfA?si=ts9cfGkrCbQhAaLC)) is created and attached to an offscreen framebuffer object (FBO) ([`off_screen_FBO`](https://youtu.be/k_L6edKHKfA?si=ts9cfGkrCbQhAaLC)).
* This texture is registered with CUDA using `cudaGraphicsGLRegisterImage` .
* Before the render kernel executes, CUDA maps this resource to [`surface`](https://youtu.be/k_L6edKHKfA?si=ts9cfGkrCbQhAaLC), a `cudaSurfaceObject_t`.
* The pixel threads write their final colors directly into this surface memory using the `surf2Dwrite` instruction.
* The OpenGL application simply uses `glBlitFramebuffer` to blast the offscreen FBO onto the default window buffer.

This guarantees a zero-copy pipeline where the frame data never leaves the GPU.

