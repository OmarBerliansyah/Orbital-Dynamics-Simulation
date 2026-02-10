# Dokumentasi Teknis Simulasi Dinamika Orbit Asteroid 2025 PN7

Dokumen ini berisi spesifikasi teknis, landasan matematis, dan panduan penggunaan perangkat lunak simulasi N-Body untuk analisis orbit asteroid 2025 PN7 menggunakan integrator IAS15 dalam kerangka kerja REBOUND.

## 1. Prasyarat Sistem dan Instalasi

Untuk menjalankan simulasi ini, lingkungan komputasi harus memenuhi spesifikasi berikut:

### Kebutuhan Perangkat Lunak

* **Bahasa Pemrograman:** Python versi 3.10 atau lebih baru.
* **Manajemen Paket:** `pip` (Python Package Installer).
* **Lingkungan Virtual (Disarankan):** `venv` atau `conda` untuk isolasi dependensi.

### Langkah Instalasi

1. Pastikan Python terinstal. Cek versi dengan perintah:
```bash
python --version

```


2. Instal seluruh dependensi (pustaka) yang diperlukan menggunakan file `requirements.txt`:
```bash
pip install -r requirements.txt

```


Pustaka utama yang digunakan meliputi: `rebound`, `numpy`, `matplotlib`, `pandas`, `astroquery` (untuk JPL Horizons), dan `pyyaml`.
3. Untuk menjalankan analisis interaktif (opsional), instal Jupyter Notebook:
```bash
pip install notebook

```



## 2. Konfigurasi Simulasi (`simulation_config.yaml`)

Seluruh parameter simulasi dikendalikan melalui file `config/simulation_config.yaml`. File ini memungkinkan pengguna mengubah parameter fisis dan numerik tanpa menyentuh kode sumber.

### 2.1. Satuan Waktu Kanonik REBOUND (2π Year Units)

REBOUND menggunakan sistem unit Gaussian kanonik dimana:
- **1 AU** = 1 (jarak)
- **1 M☉** = 1 (massa)
- **G** = k² = (2π)² AU³ yr⁻² M☉⁻¹ (konstanta gravitasi Gauss)

Oleh karena itu, **1 tahun sideral = 2π** dalam satuan kanonik REBOUND.

**Tabel Konversi Waktu:**
| Waktu Kalender | Satuan Kanonik (2π year) | Keterangan |
|----------------|--------------------------|------------|
| 1 hari         | 0.017214206              | `min_dt` standar |
| 20 tahun       | 125.66370614             | `pencatatan` interval |
| 1,000 tahun    | 6,283.185307             | 1 kyr |
| 1 Myr          | 6,283,185.307            | `t_forward`/`t_backward` |

**Rumus Konversi:**
```python
t_canonical = years_calendar × 2π
years_calendar = t_canonical / (2π)
```

### 2.2. Parameter Integrator

* **`integrator: "ias15"`**
  - **Algoritma:** IAS15 (15th order Implicit Integrator with Adaptive Step-size, Gauss-Radau spacing)
  - **Kelebihan:** Presisi tinggi (error ∼ ε¹⁵), adaptif terhadap *close encounters*, konservasi energi excellent (ΔE/E₀ < 10⁻¹²)
  - **Penggunaan:** Wajib untuk simulasi jangka panjang (> 100 kyr) dengan NEA yang bisa mengalami close approach

* **`epsilon: 1.0e-12`**
  - **Definisi:** Target error per step untuk posisi relatif
  - **Formula internal:** `|x_computed - x_exact| / |x| < ε`
  - **Trade-off:** 
    - ε = 10⁻⁹: Cepat tapi kurang akurat untuk 1 Myr
    - ε = 10⁻¹²: **Optimal** (standar paper), runtime ~30 menit untuk ±1 Myr
    - ε = 10⁻¹⁵: Sangat lambat, hanya untuk validasi numerik

* **`min_dt: 0.017214206`** (≈ 1 hari)
  - **Fungsi:** Batas bawah timestep adaptif IAS15
  - **Trigger:** Saat close encounter < 0.01 AU (Hill sphere Earth)
  - **Catatan Kritis:** 
    - Nilai 0 (unlimited adaptive) hanya untuk sistem dengan Bulan sebagai partikel terpisah
    - Nilai terlalu kecil (< 0.001 hari) bisa memperlambat drastis tanpa manfaat signifikan
    - Untuk simulasi tanpa Bulan (hanya 8 planet + asteroid), 1 hari sudah cukup aman

### 2.3. Parameter Waktu Simulasi

* **`t_forward: 6283185.307`** (1 Myr dalam 2π units)
  - Integrasi dari epoch (2025 Nov 21) ke masa depan (+1 juta tahun)
  
* **`t_backward: -6283185.307`** (-1 Myr dalam 2π units)
  - Integrasi dari epoch ke masa lalu (-1 juta tahun)

* **`pencatatan: 125.66370614`** (20 tahun)
  - **Justifikasi:** Periode orbit 2025 PN7 ≈ 1.003 tahun ≈ periode Bumi
  - Menyimpan data setiap 20 tahun menghasilkan **~100,000 snapshots** untuk ±1 Myr
  - Resolusi cukup untuk menangkap transisi QS ↔ HS (timescale ~10² - 10³ tahun)
  - Trade-off storage: File `.bin` ~1.3 GB untuk 10 clones

### 2.4. Kondisi Awal

* **`epoch_jd: 2461000.5`** (2025 November 21.0 TDB)
  - Julian Date sesuai observasi JPL SBDB terkini
  - TDB (Barycentric Dynamical Time): Standar ephemeris NASA

* **`ASTEROID_ELEMENTS`** (Orbital elements pada epoch):
  ```yaml
  a: 1.000989691116769 AU          # Semi-major axis
  e: 0.1079300622163035            # Eccentricity
  inc: 1.975540282067409°          # Inclination
  Omega: 112.2503710513156°        # Longitude of ascending node (RAAN)
  omega: 79.88819471004052°        # Argument of perihelion
  M: 217.2302462992091°            # Mean anomaly
  ```
  **Catatan:** Sudut (inc, Ω, ω, M) dalam **degrees** di config, otomatis dikonversi ke **radians** saat load ke REBOUND.

### 2.5. Clone Generation Strategy (Uncertainty Quantification)

**Tujuan:** Quantifikasi propagasi ketidakpastian observasi ke prediksi orbit jangka panjang.

* **`enabled: true`** → Aktifkan analisis probabilistik
* **`n_clones: 10`** → 10 variasi orbit (trade-off antara statistik vs runtime)
* **`sigma_multiplier: 3.0`** → Sampling dalam **3σ confidence interval** (99.7% coverage)

#### Algoritma Pembangkitan Clone

```python
np.random.seed(42)  # Reproducibility

for i in range(n_clones):
    for element in [a, e, inc, Omega, omega, M]:
        clone[element] = np.random.normal(
            nominal[element],               # Mean
            3.0 × uncertainties[element]    # Std dev
        )
```

**Asumsi:** Parameter ketidakpastian **tidak berkorelasi** (matriks kovariansi diagonal). Ini simplifikasi yang reasonable karena JPL SBDB hanya menyediakan σ individual, bukan full covariance matrix.

#### Uncertainties (1σ dari JPL SBDB)

| Parameter | Uncertainty (1σ) | Komentar |
|-----------|------------------|----------|
| a         | 2.04 × 10⁻⁸ AU   | ~3 km (sangat presisi) |
| e         | 1.42 × 10⁻⁷      | Δe ∼ 0.0001% |
| inc       | 2.70 × 10⁻⁶°     | ~0.01 arcsec |
| Ω         | 5.87 × 10⁻⁵°     | ~0.2 arcsec |
| ω         | 4.35 × 10⁻⁵°     | ~0.16 arcsec |
| M         | 4.51 × 10⁻⁵°     | ~0.16 arcsec |

**Interpretasi 3σ Range:**
- Clone semi-major axes spread: a_nominal ± 61 km
- Clone eccentricities: e_nominal ± 4.3 × 10⁻⁷

**Kenapa 3σ?** Untuk coverage 99.7% dari distribusi Gaussian. Jika hanya 1σ, hanya 68% kemungkinan yang tercover.

### 2.6. Parameter Analisis

* **`coorbital_threshold: 0.03 AU`**
  - **Justifikasi Fisik:** 
    - Hill sphere radius Bumi: R_H = a_E × (m_E/3m_☉)^(1/3) ≈ **0.01 AU**
    - Co-orbital region: ~3 R_H ≈ **0.03 AU**
  - **Kriteria deteksi:** |a_asteroid - a_Earth| < 0.03 AU → flagged as potentially co-orbital

* **`qs_libration_threshold: 120°`**
  - **Definisi Domain (Namouni 1999):**
    - |λ_r| < 60°: **Domain I** (Quasi-Satellite, QS)
    - 60° < |λ_r| < 120°: **Domain II** (Passing/Transition)
    - |λ_r| > 120°: **Domain III** (Horseshoe, HS)
  - QS detection: max(|λ_r|) dalam window < 120°

* **`window_size_qs_detection: 500 years`**
  - Sliding window untuk klasifikasi konfigurasi
  - **Rationale:** Periode librasi QS/HS ∼ 100-1000 tahun, window 500 tahun cukup untuk capture 1 cycle penuh



## 3. Struktur Modul Utama

Perangkat lunak ini dibangun menggunakan paradigma Pemrograman Berorientasi Objek (OOP) dengan tiga kelas utama:

1. **`OrbitalSimulation` (di `src/integration.py`):**
Kelas inti yang menangani inisialisasi partikel, pengaturan integrator REBOUND, dan eksekusi integrasi waktu maju/mundur.
2. **`OrbitAnalyzer` (di `src/analysis.py`):**
Kelas pemroses data yang membaca hasil simulasi mentah (biner), mengekstrak elemen orbit, dan menghitung parameter turunan (seperti parameter Tisserand dan sudut resonansi).
3. **`TransitionDetector` (di `src/analysis.py`):**
Kelas diagnostik untuk mendeteksi perubahan status dinamis, seperti perpindahan kelas NEA (Apollo/Aten) atau transisi mode ko-orbital (Quasi-satellite/Horseshoe).

## 4. Mathematical Foundations

Bagian ini menjelaskan fondasi matematis yang digunakan dalam simulasi dengan derivasi lengkap.

### 4.1. Mean Longitude Calculation

**Mean longitude (λ)** adalah kombinasi dari tiga sudut orbit:

$$\lambda = \Omega + \omega + M$$

Dimana:
- **Ω** (Omega): *Longitude of Ascending Node* (RAAN) — sudut dari vernal equinox ke titik ascending node
- **ω** (omega): *Argument of Perihelion* — sudut dari ascending node ke perihelion
- **M**: *Mean Anomaly* — sudut fiktif untuk posisi orbit rata-rata

**Catatan Penting:**
- Input dari REBOUND: **radians**
- Output untuk visualisasi: **degrees** (konversi: deg = rad × 180/π)

### 4.2. Relative Mean Longitude (λᵣ) dan Angle Wrapping

**Definisi:**
$$\lambda_r = \lambda_{\text{asteroid}} - \lambda_{\text{Earth}}$$

Karena λ bersifat **siklik** (periodic dengan periode 360°), maka selisih perlu di-*wrap* ke range [-180°, 180°]:

```python
def wrap_angle(angle, lower=-np.pi, upper=np.pi):
    """Wrap angle to [lower, upper] range."""
    period = upper - lower
    return lower + ((angle - lower) % period)
```

**Contoh:**
- λ_ast = 350°, λ_Earth = 10° → λᵣ_raw = 340° → **wrapped to -20°**
- λ_ast = 10°, λ_Earth = 350° → λᵣ_raw = -340° → **wrapped to +20°**

**Kenapa wrapping penting?**
- Tanpa wrapping: λᵣ bisa lompat dari 359° ke 1° (diskontinuitas artifisial)
- Setelah wrapping: Transisi smooth dari -180° ke +180° merepresentasikan **crossing point** yang fisiknya bermakna

### 4.3. Tisserand Parameter (Relativistic Constant of Motion)

**Formula:**
$$T_p = \frac{a_p}{a} + 2\sqrt{\frac{a}{a_p}(1-e^2)} \cos(i)$$

Dimana:
- **aₚ**: Semi-major axis planet referensi (AU)
- **a, e, i**: Elemen orbit asteroid

**Derivasi (Restricted Circular Three-Body Problem):**

Dalam CR3BP (Circular Restricted Three-Body Problem), Jacobi constant **C** adalah:
$$C = 2\Omega - v^2$$

Untuk orbit dengan eksentrisitas kecil dan perturbasi lemah, **C dapat didekati** oleh Tisserand parameter:
$$T \approx 3 - C$$

**Interpretasi Fisik:**
- **T ≈ konstan** selama encounter → ukuran "kekuatan" gravitasi planet
- **T < 3**: Asteroid tipe Apollo (crosses Earth's orbit)
- **T ≈ 3**: Near-Earth Asteroid dengan orbit Earth-like
- **T > 3**: Interior orbit (Venus-crossing, dll.)

**Untuk Bumi (a_E = 1 AU):**
$$T_{Earth} = \frac{1}{a} + 2\sqrt{a(1-e^2)} \cos(i)$$

### 4.4. Co-orbital Detection Threshold

**Threshold:** Δa = |a_asteroid - a_Earth| < 0.03 AU

**Derivasi Hill Sphere:**

Hill sphere radius untuk Bumi:
$$R_H = a_E \left(\frac{m_E}{3M_☉}\right)^{1/3}$$

Dengan:
- m_E = 3.003 × 10⁻⁶ M☉ (massa Bumi dalam solar mass)
- a_E = 1 AU

Maka:
$$R_H = 1 \times \left(\frac{3.003 \times 10^{-6}}{3}\right)^{1/3} \approx 0.01 \text{ AU}$$

**Co-orbital region:** ~2-3 × R_H ≈ **0.02-0.03 AU**

Oleh karena itu, threshold 0.03 AU adalah **batas luar** dimana gravitasi Bumi masih signifikan mempengaruhi dinamika asteroid.

### 4.5. Co-rotating Frame Transformation

**Tujuan:** Transformasi ke frame rotasi dimana Bumi selalu di posisi (+x, 0).

**Rotation Matrix:**
$$\begin{bmatrix} x' \\ y' \end{bmatrix} = 
\begin{bmatrix} 
\cos(\lambda_E) & \sin(\lambda_E) \\
-\sin(\lambda_E) & \cos(\lambda_E)
\end{bmatrix}
\begin{bmatrix} x - x_E \\ y - y_E \end{bmatrix}$$

Dimana λ_E adalah true longitude Bumi (dihitung dari arctan2(y_E, x_E)).

**Hasil:** 
- Earth position: (r_E, 0) dimana r_E ≈ 1 AU
- Sun-Earth line: selalu di sumbu x
- Lagrange points: stasioner di frame ini

**Implementasi:**
```python
def transform_to_corotating(x_ast, y_ast, x_earth, y_earth):
    lambda_earth = np.arctan2(y_earth, x_earth)
    
    x_rel = x_ast - x_earth
    y_rel = y_ast - y_earth
    
    x_rot = x_rel * np.cos(-lambda_earth) - y_rel * np.sin(-lambda_earth)
    y_rot = x_rel * np.sin(-lambda_earth) + y_rel * np.cos(-lambda_earth)
    
    return x_rot, y_rot
```

## 5. Algorithm Details: IAS15 Integrator

### 5.1. IAS15 Adaptive Timestep Strategy

**IAS15** (*Implicit Adams-Bashforth-Moulton 15th order*) dengan **Gauss-Radau spacings** adalah integrator symplectic-like dengan error control adaptif.

**Timestep Selection Algorithm:**

1. **Estimasi Local Truncation Error (LTE):**
   $$\text{LTE} \approx ||x^{(15)} - x^{(14)}|| / ||x||$$
   
2. **Comparison dengan ε (epsilon):**
   - Jika LTE < ε → **Accept step**, timestep bisa naik
   - Jika LTE > ε → **Reject step**, timestep turun (factor ~0.8)

3. **New timestep proposal:**
   $$dt_{\text{new}} = 0.95 \times dt_{\text{old}} \times \left(\frac{\epsilon}{\text{LTE}}\right)^{1/15}$$
   
   Factor 0.95 adalah **safety margin**.

4. **Minimum timestep constraint:**
   - If dt_new < min_dt → force dt = min_dt
   - **Trigger condition:** Close approach < 0.01 AU (Earth Hill sphere)

**Contoh Real Case:**
- **Far from planets** (a ≈ 1 AU, no encounters): dt ≈ 10-30 hari
- **Close approach** (d < 0.01 AU): dt → min_dt ≈ **1 hari**
- **Extreme case** (Moon separation): dt bisa turun ke **0.001 hari** (jika min_dt=0)

### 5.2. Checkpoint & Resume Mechanism

**Format:** REBOUND SimulationArchive (`.bin` binary format)

**Save strategy:**
```python
sim.save_to_file(output_file, interval=pencatatan, delete_file=True)
```
- `interval=125.66` (20 tahun) → snapshot setiap 20 tahun
- `delete_file=True` → overwrite jika file sudah ada

**File structure:**
```
sim_forward.bin:
  ├─ Header (metadata: N particles, integrator settings)
  ├─ Snapshot @ t=0
  ├─ Snapshot @ t=20 yr
  ├─ Snapshot @ t=40 yr
  ...
  └─ Snapshot @ t=1 Myr
```

**Resume dari checkpoint:**
```python
sa = rebound.Simulationarchive('sim_forward.bin')
sim = sa[-1]  # Load last snapshot
sim.integrate(sim.t + additional_time)
```

**Advantage:**
- Memory efficient (only store positions, not velocities derivatives)
- Can restart simulation from any snapshot tanpa recompute
- File size: ~50 MB per 100k snapshots untuk 10 clones

### 5.3. Conservation Error Monitoring

**Energy Error:**
$$\frac{\Delta E}{E_0} = \frac{|E(t) - E(0)|}{|E(0)|}$$

Dimana:
$$E = \frac{1}{2}\sum_i m_i v_i^2 - G\sum_{i<j}\frac{m_i m_j}{r_{ij}}$$

**Angular Momentum Error:**
$$\frac{\Delta L}{L_0} = \frac{||\mathbf{L}(t) - \mathbf{L}(0)||}{||\mathbf{L}(0)||}$$

Dimana:
$$\mathbf{L} = \sum_i m_i (\mathbf{r}_i \times \mathbf{v}_i)$$

**Acceptance Thresholds:**
- **Excellent:** ΔE/E₀ < 10⁻¹² (IAS15 dengan ε=10⁻¹², typical)
- **Good:** ΔE/E₀ < 10⁻⁹ 
- **Warning:** ΔE/E₀ > 10⁻⁸ → rerun dengan ε lebih kecil
- **Critical:** ΔE/E₀ > 10⁻⁶ → results unreliable

**Praktik di simulasi ini:**
```python
initial_energy = sim.energy()
# ... integrate ...
final_energy = sim.energy()
energy_error = abs((final_energy - initial_energy) / initial_energy)

if energy_error > 1e-8:
    logger.warning(f"Energy error: {energy_error:.2e}")
```

## 6. Modul Pengambilan Data (`src/horizon_fetch.py`)

Modul ini bertanggung jawab menarik data ephemeris presisi tinggi dari layanan NASA JPL HORIZONS.

### Fungsi Utama

* **`fetch_planet_state_vectors` & `fetch_moon_state_vector`:**
Mengambil posisi  dan kecepatan  planet-planet dan Bulan pada *epoch* yang ditentukan.
* **Konversi Unit (Krusial):**
Data kecepatan dari JPL umumnya dalam satuan `AU/hari`. Modul ini secara otomatis mengonversi kecepatan ke satuan kanonik REBOUND (Gaussian units) menggunakan konstanta gravitasi Gauss :



Dimana . Tanpa konversi ini, orbit tidak akan stabil.

## 5. Modul Integrasi Numerik (`src/integration.py`)

### Metodologi

Integrasi dilakukan dalam kerangka acuan *Center of Momentum* (CoM) Tata Surya untuk meminimalkan *drift* numerik.

### Fungsi Utama

* **`setup_integrator`:** Mengonfigurasi IAS15 dan memindahkan sistem ke CoM.
* **`generate_clone_initial_conditions`:** Membangkitkan populasi klon menggunakan distribusi normal multivariat (asumsi parameter tidak berkorelasi untuk penyederhanaan) berdasarkan matriks kovariansi (diagonal ) dari data observasi.
* **`integrate_forward` / `integrate_backward`:** Menjalankan loop integrasi. Fungsi ini menyimpan status simulasi ke file biner `.bin` (SimulationArchive) setiap interval waktu tertentu (`pencatatan`) untuk efisiensi memori dan memungkinkan analisis *post-processing*.

## 8. Modul Analisis (`src/analysis.py`)

Modul ini menghitung parameter dinamis dari arsip simulasi.

### 8.1. Parameter Matematis yang Dihitung

1. **Elemen Orbit (a, e, inc, Ω, ω, M):** Diekstrak langsung dari *state vectors* partikel relatif terhadap Matahari menggunakan algoritma bawaan REBOUND.

2. **Sudut Resonansi (λᵣ):**
Parameter kunci untuk mendeteksi status ko-orbital (resonansi gerak rata-rata 1:1).

$$\lambda_r = \lambda_{\text{asteroid}} - \lambda_{\text{Earth}}$$
$$\lambda = \Omega + \omega + M$$

Dimana λ adalah *mean longitude* asteroid, dan λ_E adalah *mean longitude* Bumi. Sudut dibungkus (wrapped) dalam rentang [-180°, 180°].

3. **Parameter Tisserand (T):**
Kuantitas yang kekal (secara pendekatan) dalam *Restricted Three-Body Problem*, digunakan untuk mengklasifikasikan interaksi dengan planet p:

$$T_p = \frac{a_p}{a} + 2\sqrt{\frac{a}{a_p}(1-e^2)} \cos(i)$$

4. **Klasifikasi Domain Namouni (1999):**
Logika klasifikasi ko-orbital berdasarkan amplitudo librasi sudut λᵣ:
* **Quasi-Satellite (QS):** |λᵣ| < 60° (librasi di sekitar 0°).
* **Horseshoe (HS):** Librasi mencakai ±180° (seringkali 120° < |λᵣ| < 180°).
* **Passing:** Sirkulasi penuh (λᵣ dari -180° hingga +180°).

### 8.2. Classification Decision Trees

#### 8.2.1. Co-orbital Configuration Classification

**Input:** Time series λᵣ dalam sliding window (default: 500 tahun)

```python
def classify_coorbital_config(lambda_r_window):
    """
    Klasifikasi berdasarkan range dan center librasi.
    """
    lambda_r_deg = np.degrees(lambda_r_window)
    
    libration_range = max(lambda_r_deg) - min(lambda_r_deg)
    libration_center = (max(lambda_r_deg) + min(lambda_r_deg)) / 2
    
    # Decision tree
    if libration_range > 300:
        return "Passing/Circulation"
    elif libration_range < 120:
        if abs(libration_center) < 30:
            return "Quasi-Satellite"
        elif abs(abs(libration_center) - 180) < 30:
            return "Quasi-Satellite"  # QS around ±180° (rare)
        else:
            return "Horseshoe (narrow)"
    else:  # 120 <= range <= 300
        return "Horseshoe (wide)"
```

**Logic Rationale:**
- **Range > 300°:** λᵣ sweeps almost full circle → circulation, not libration
- **Range < 120° + center near 0°:** Classic QS (Domain I)
- **Range 120-300°:** Horseshoe with amplitude intermediate

#### 8.2.2. Namouni Domain Classification

**Input:** Instantaneous (e, λᵣ) values

```python
def _classify_namouni_domain(e, lambda_r):
    """
    Classify based on Namouni (1999) phase portrait domains.
    """
    lambda_r_deg = abs(np.degrees(lambda_r))
    
    # Domain boundaries
    lambda_crit_qs = 60   # QS upper bound
    lambda_crit_hs = 120  # HS boundary
    
    if lambda_r_deg < lambda_crit_qs:
        return "Domain I (Quasi-Satellite)"
    elif lambda_crit_qs <= lambda_r_deg < lambda_crit_hs:
        return "Domain II (Passing)"
    elif lambda_crit_hs <= lambda_r_deg < 160:
        return "Domain III (Horseshoe - Narrow)"
    else:
        return "Passing/Circulation"
```

**Namouni (1999) Theoretical Boundaries:**

| Domain | λᵣ Range | Eccentricity | Interpretation |
|--------|----------|--------------|----------------|
| **I**   | \|λᵣ\| < 60° | Low (e < 0.1) | Quasi-Satellite: asteroid "follows" Earth |
| **II**  | 60° < \|λᵣ\| < 120° | Medium | Transition zone (unstable) |
| **III** | \|λᵣ\| > 120° | High (e > 0.05) | Horseshoe: asteroid loops around L4/L5 |

**Important Note:** Batas ini adalah **approximation** untuk sistem Earth-like. Batas eksak bergantung pada:
- μ = m_E / (m_E + m_☉) (mass ratio)
- Jacobi constant C
- Initial conditions

### 8.3. Transition Detection Algorithm

**Objective:** Detect time when orbital configuration changes (e.g., QS → HS)

**Method:** Sliding window comparison

```python
def detect_qshs_transitions_with_statistics(window_size=100):
    """
    Detect configuration transitions across nominal + clones.
    """
    n_time = len(time)
    half_window = window_size // 2
    
    # Classify each timestep
    configs_nominal = []
    for t in range(n_time):
        window_start = max(0, t - half_window)
        window_end = min(n_time, t + half_window)
        
        lambda_r_window = lambda_r_nominal[window_start:window_end]
        config = classify_coorbital_config(lambda_r_window)
        configs_nominal.append(config)
    
    # Detect transitions (changes between consecutive timesteps)
    transitions = []
    for t in range(1, n_time):
        if configs_nominal[t] != configs_nominal[t-1]:
            transitions.append({
                'time': time[t],
                'from': configs_nominal[t-1],
                'to': configs_nominal[t]
            })
    
    return transitions
```

**Output Example:**
```
Transition detected at t = -813,940 years:
  From: Quasi-Satellite
  To:   Horseshoe (wide)
  
Transition detected at t = +245,123 years:
  From: Horseshoe (wide)
  To:   Passing/Circulation
```

### 8.4. Statistical Analysis Across Clones

**Probabilistic Transition Analysis:**

```python
transition_statistics = {
    'QS → HS': {
        'probability': 80.0,           # 8/10 clones experienced this
        'n_occurrences': 15,           # Happened 15 times total
        'n_clones_affected': 8,        # Unique clones
        'median_time': -450,000 yr,
        'std_time': 23,456 yr
    }
}
```

**Interpretation:**
- **80% probability:** 8 dari 10 clones mengalami transisi QS → HS
- **median_time = -450 kyr:** Transisi paling sering di masa lalu
- **std_time = 23 kyr:** Spread timing ~23,000 tahun (indikator chaos level)

**Chaos Indicator:**
- σ(transition_time) < 10 kyr: **Low chaos** (deterministic)
- σ(transition_time) > 50 kyr: **High chaos** (unpredictable)

## 9. Modul Visualisasi (`src/visualization.py`)

Modul ini menghasilkan grafik kualitas publikasi (*publication-quality plots*) sesuai standar jurnal fisika/astronomi.

### 9.1. Plot Styling Standards

**Configuration (applied via `setup_plot_style()`):**
```python
mpl.rcParams['figure.dpi'] = 300                  # Publication quality
mpl.rcParams['font.size'] = 10
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
mpl.rcParams['savefig.bbox'] = 'tight'
mpl.rcParams['grid.alpha'] = 0.3
```

**Rationale:**
- **DPI 300:** Minimum untuk print journals
- **Serif fonts:** Standard scientific publishing (LaTeX-like)
- **Tight bbox:** Remove unnecessary whitespace

### 9.2. Colormap Choices

| Plot Type | Colormap | Reason |
|-----------|----------|--------|
| Time evolution | `viridis` | Perceptually uniform, colorblind-safe |
| Phase portrait | `plasma` | High contrast untuk density plots |
| Diverging data | `RdBu` | Red-Blue untuk positive-negative |

**Avoid:** `jet` (tidak uniform, misleading untuk scientific data)

### 9.3. Data Downsampling Strategy

**Problem:** Raw data ~100,000 points → file size besar, rendering lambat

**Solution:** Adaptive sampling
```python
MAX_POINTS = 15000
step = max(1, len(time) // MAX_POINTS)
x_plot = x[::step]  # Take every `step`-th point
```

**Trade-offs:**
| MAX_POINTS | File Size | Rendering Speed | Detail Loss |
|------------|-----------|-----------------|-------------|
| 100,000    | 50 MB     | 30 sec          | None        |
| 15,000     | 2 MB      | 2 sec           | Minimal     |
| 5,000      | 500 KB    | 0.5 sec         | Noticeable  |

**Recommendation:** 15,000 points optimal untuk balance

### 9.4. Namouni Phase Portrait Technical Specs

**Coordinate System:**
- **X-axis:** ωᵣ or λᵣ (relative longitude, degrees)
- **Y-axis:** eᵣ (relative eccentricity)

**Domain Visualization:**
```python
# Vertical boundaries
ax.axvline(x=-60, linestyle=':', linewidth=1.5, color='black', alpha=0.6)
ax.axvline(x=60, linestyle=':', linewidth=1.5, color='black', alpha=0.6)
ax.axvline(x=-120, linestyle=':', linewidth=1.5, color='black', alpha=0.6)
ax.axvline(x=120, linestyle=':', linewidth=1.5, color='black', alpha=0.6)

# Background shading
ax.axvspan(-60, 60, alpha=0.06, color='blue', zorder=0)     # Domain I
ax.axvspan(120, 180, alpha=0.06, color='green', zorder=0)   # Domain III right
ax.axvspan(-180, -120, alpha=0.06, color='green', zorder=0) # Domain III left

# Text labels with boxes
ax.text(0, y_position, 'DOMAIN I\n(Quasi-Satellite)',
        fontsize=12, fontweight='bold', color='darkblue',
        bbox=dict(facecolor='white', edgecolor='darkblue', 
                 linewidth=2.0, alpha=0.9),
        ha='center', va='center', zorder=10)
```

**Label Position Algorithm:**
```python
e_max_display = min(0.25, np.percentile(e_r, 99))  # Adaptive Y-limit
label_y_low = e_max_display * 0.12   # Bottom labels at 12% height
label_y_mid = e_max_display * 0.50   # Middle labels at 50% height
```

### 9.5. Co-rotating Frame Transformation for Visualization

**Rotation Matrix Application:**
```python
lambda_earth = np.arctan2(y_earth, x_earth)

# Relative position
x_rel = x_ast - x_earth
y_rel = y_ast - y_earth

# Rotate
cos_l = np.cos(-lambda_earth)
sin_l = np.sin(-lambda_earth)

x_rot = x_rel * cos_l - y_rel * sin_l
y_rot = x_rel * sin_l + y_rel * cos_l
```

**Result Interpretation:**
- **Earth:** Always at (1 AU, 0) on +X axis
- **Sun:** At origin (0, 0)
- **L4/L5:** At (0.5 AU, ±0.866 AU) forming equilateral triangle
- **Asteroid trajectory:** Shows motion relative to Earth-fixed frame

### 9.6. Zoom Plots for Transition Details

**Purpose:** Show fine-structure of QS ↔ HS transitions (like in published papers)

**Implementation:**
```python
def plot_zoomed_transition(time, lambda_r, a, t_start, t_end, output_file):
    """
    Plot detail window untuk melihat satu transition event.
    """
    mask = (time >= t_start) & (time <= t_end)
    
    # Slice data
    t_slice = time[mask]
    lambda_r_slice = np.degrees(lambda_r[mask])
    a_slice = a[mask]
    
    fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Panel 1: Resonant angle evolution
    ax[0].plot(t_slice/1e3, lambda_r_slice, 'k-', linewidth=1.5)
    ax[0].axhline(0, color='blue', linestyle='--', label='QS center')
    ax[0].axhline(180, color='green', linestyle='--', label='HS center')
    ax[0].axhline(-180, color='green', linestyle='--')
    
    # Domain shading
    ax[0].fill_between(t_slice/1e3, -60, 60, alpha=0.1, color='blue')
    ax[0].fill_between(t_slice/1e3, 120, 180, alpha=0.1, color='green')
    
    ax[0].set_ylabel(r'$\lambda_r$ (°)')
    ax[0].set_ylim([-200, 200])
    
    # Panel 2: Semi-major axis
    ax[1].plot(t_slice/1e3, a_slice, 'k-', linewidth=1.5)
    ax[1].axhline(1.0, color='blue', linestyle=':', label="Earth's orbit")
    ax[1].set_ylabel('a (AU)')
    ax[1].set_xlabel('Time (kyr)')
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
```

**Typical Window:** 5,000 - 20,000 years (captures 5-20 orbital periods)

## 10. Edge Cases & Error Handling

### 10.1. Close Encounter Protocol

**Trigger Condition:** 
- Distance d < 0.01 AU (≈ 3 Earth radii)
- Atau: d < R_Hill = 0.01 AU

**Automated Actions:**

1. **Timestep Reduction:**
   ```python
   if d < 0.01:
       # IAS15 automatically reduces dt → min_dt
       effective_dt = max(min_dt, computed_dt)
   ```
   
2. **Logging:**
   ```python
   logger.warning(f"Close encounter at t={t/2π:.1f} yr: d={d:.6f} AU")
   ```
   
3. **Extra Snapshot (Optional):**
   - Save additional checkpoint saat d < 0.001 AU
   - Untuk analisis detail encounter geometry

**Important:** Simulasi **TIDAK** di-terminate. Asteroid terus di-track bahkan setelah close approach.

### 10.2. Ejection Detection

**Criteria:** 
- **Hyperbolic orbit:** e > 1.0
- **Solar escape velocity:** v > √(2GM☉/r)

**Detection Algorithm:**
```python
if e > 1.0:
    logger.info(f"Particle ejected at t={t/2π:.1f} yr")
    logger.info(f"  e = {e:.4f}, a = {a:.4f} AU (negative)")
    ejection_flag = True
```

**Response Strategy:**
1. **Mark particle** sebagai "ejected" di metadata
2. **Continue tracking:** Partikel TIDAK dihapus dari simulasi
3. **Statistical analysis:** Count berapa % clones yang eject

**Rationale:** 
- Untuk NEA chaotic systems, beberapa clones bisa eject sementara lainnya tetap bound
- Data ejection time penting untuk probabilistic risk assessment

### 10.3. Collision Detection

**Radius Bumi:** R_E = 4.26 × 10⁻⁵ AU (6,371 km)

**Collision Criterion:**
```python
if d < R_Earth:
    logger.critical(f"COLLISION with Earth at t={t/2π:.1f} yr!")
    collision_time = t
    collision_flag = True
```

**Current Implementation:** 
- **Detection only** (flag + log)
- Particle **NOT removed** (continue as penetrating orbit)
- Future: Implement `rebound.collision` for automatic removal

**Statistical Output:**
```
Clone Analysis:
  - 0/10 clones collided with Earth
  - 2/10 clones ejected (e > 1)
  - 8/10 clones remained bound
```

### 10.4. Conservation Error Threshold Management

**Monitoring:**
```python
initial_E = sim.energy()
initial_L = sim.angular_momentum()

# After integration
final_E = sim.energy()
final_L = sim.angular_momentum()

energy_error = abs((final_E - initial_E) / initial_E)
L_error = np.linalg.norm(final_L - initial_L) / np.linalg.norm(initial_L)
```

**Response Levels:**

| Error Level | ΔE/E₀ | ΔL/L₀ | Action |
|-------------|-------|-------|--------|
| **Excellent** | < 10⁻¹² | < 10⁻¹² | Accept, continue |
| **Good** | < 10⁻⁹ | < 10⁻⁹ | Accept, log warning |
| **Warning** | < 10⁻⁸ | < 10⁻⁸ | Accept, recommend re-run |
| **Critical** | > 10⁻⁸ | > 10⁻⁸ | **Reject**, must re-run |

**Critical Error Protocol:**
```python
if energy_error > 1e-8:
    logger.error(f"Energy error exceeded threshold: {energy_error:.2e}")
    logger.error("Possible causes:")
    logger.error("  1. epsilon too large (try 1e-13)")
    logger.error("  2. min_dt too large during close encounter")
    logger.error("  3. Numerical instability (check for NaN)")
    
    # Save checkpoint before termination
    sim.save('emergency_checkpoint.bin')
    
    # Recommendation
    print("RECOMMENDATION: Re-run with:")
    print("  epsilon: 1e-13")
    print("  min_dt: 0.001 (if Moon included)")
```

### 10.5. Numerical Instabilities (NaN/Inf Detection)

**Causes:**
1. **Particle too close to Sun:** r < 0.001 AU
2. **Velocity overflow:** v > 100 AU/yr (unrealistic)
3. **Timestep collapse:** dt → 0 due to singularity

**Detection:**
```python
if np.isnan(particle.x) or np.isinf(particle.x):
    logger.critical("NaN/Inf detected in particle position!")
    logger.critical(f"  Particle: {particle.hash}")
    logger.critical(f"  Time: {sim.t / (2*np.pi):.1f} yr")
    
    # Diagnostic info
    logger.critical(f"  Last valid state:")
    logger.critical(f"    r = {last_valid_r:.6f} AU")
    logger.critical(f"    v = {last_valid_v:.6f} AU/yr")
    
    raise RuntimeError("Simulation corrupted by NaN/Inf")
```

**Prevention:**
- Set `min_dt` appropriately (never 0 unless necessary)
- Monitor particle-Sun distance
- Use `sim.move_to_com()` to prevent drift

### 10.6. File I/O Error Handling

**Common Issues:**

1. **Disk Space Full:**
```python
try:
    sim.save_to_file(output_file, interval=pencatatan)
except IOError as e:
    logger.error(f"Cannot write to {output_file}: {e}")
    logger.error(f"Check disk space: df -h")
    raise
```

2. **Corrupted Archive:**
```python
try:
    sa = rebound.Simulationarchive('sim_forward.bin')
except Exception as e:
    logger.error(f"Archive corrupted: {e}")
    logger.error("Attempting to recover from last checkpoint...")
    
    # Try to load last valid snapshot
    for i in range(len(sa)-1, -1, -1):
        try:
            sim = sa[i]
            logger.info(f"Recovered from snapshot {i}")
            break
        except:
            continue
```

3. **Pickle Load Failure:**
```python
try:
    with open('data/results/asteroid_data.pkl', 'rb') as f:
        data = pickle.load(f)
except (FileNotFoundError, pickle.UnpicklingError) as e:
    logger.error(f"Cannot load analysis results: {e}")
    logger.error("Re-run analysis: python scripts/03_analyze_results.py")
    sys.exit(1)
```

### 10.7. Memory Management for Large Datasets

**Problem:** 10 clones × 100k snapshots × 13 variables = ~1 GB RAM

**Mitigation Strategies:**

1. **Chunked Loading:**
```python
def load_data_chunked(archive_file, chunk_size=10000):
    """Load simulation archive in chunks to reduce memory."""
    sa = rebound.Simulationarchive(archive_file)
    
    for i in range(0, len(sa), chunk_size):
        chunk_end = min(i + chunk_size, len(sa))
        
        # Process chunk
        for sim in sa[i:chunk_end]:
            yield extract_data(sim)
```

2. **Selective Variable Loading:**
```python
# Don't load all 13 variables if not needed
data_minimal = {
    'time': time,
    'a': a,
    'e': e,
    'lambda_r': lambda_r  # Only essential variables
}
```

3. **Downsampling Early:**
```python
# Sample every 10th snapshot during extraction
step = 10
data_sampled = extract_data(archive, step=step)
# Reduces memory by 10×
```

### 10.8. Reproducibility & Random Seed

**Issue:** Clone generation uses `np.random.normal()` → different results setiap run

**Solution:** Fixed seed
```python
np.random.seed(42)  # Hardcoded in src/integration.py line 124

for i in range(n_clones):
    clone = np.random.normal(nominal, sigma)
```

**Verification:**
```bash
# Run 1
python scripts/02_run_integration.py

# Run 2 (should give identical clone orbits)
python scripts/02_run_integration.py

# Compare
diff data/processed/sim_forward.bin data/processed/sim_forward_run2.bin
# Should be identical (binary diff = 0)
```

**Important for:**
- Paper reproducibility
- Debugging
- Validation against published results

## 11. Modul Visualisasi (`src/visualization.py`)

### Plot Utama dan Transformasi

1. **Phase Portrait ( vs ):**
Memetakan evolusi fasa ko-orbital. Visualisasi ini membagi area grafik menjadi **Domain I** (QS), **Domain II** (Passing), dan **Domain III** (Horseshoe) sesuai referensi Rezky et al. (2020).
2. **Kerangka Koorotasi (Co-rotating Frame):**
Transformasi koordinat dari inersia heliosentris  ke kerangka berputar yang dikunci pada posisi Bumi.



Dalam kerangka ini, Bumi selalu berada (kira-kira) di sumbu stasioner, memudahkan visualisasi orbit *kidney-bean* (QS) atau tapal kuda.
3. **Spaghetti Plot (Evolusi Orbit):**
Menampilkan evolusi elemen orbit () untuk lintasan nominal dan seluruh klon, divisualisasikan dengan pita ketidakpastian (klon digambar transparan).

## 8. Panduan Eksekusi Program

Berikut adalah urutan perintah standar untuk menjalankan simulasi penuh dari awal hingga akhir:

**Langkah 1: Pengambilan Data (Fetching)**
Mengunduh data orbit terbaru dari JPL Horizons dan menyimpannya sebagai file pickle.

```bash
python scripts/01_fetch_data.py

```

**Langkah 2: Integrasi Numerik**
Menjalankan simulasi N-Body (memakan waktu paling lama, bergantung pada `t_forward`/`t_backward`). Output berupa file `.bin`.

```bash
python scripts/02_run_integration.py --direction forward (1 juta tahun ke depan saja)
python scripts/02_run_integration.py --direction backward (1 juta tahun ke belakang saja)
python scripts/02_run_integration.py --direction both (1 tahun ke depan dan belakang)


```

**Langkah 3: Analisis Data**
Mengekstrak data dari file `.bin` dan menghitung parameter statistik serta transisi orbit. Output berupa file `.pkl` dan `summary.txt`.

```bash
python scripts/03_analyze_results.py

```

**Langkah 4: Visualisasi**
Membaca hasil analisis dan mencetak grafik (PNG/PDF) ke dalam folder `figures/`.

```bash
python scripts/04_generate_plots.py

```

---