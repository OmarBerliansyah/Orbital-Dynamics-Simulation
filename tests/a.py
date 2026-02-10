import rebound
import os
import sys

def bedah_file(filename):
    print(f"\n📂 MEMBEDAH FILE: {filename}")
    
    if not os.path.exists(filename):
        print("   ❌ File TIDAK DITEMUKAN!")
        return

    try:
        # 1. Coba Buka (Tes Integritas)
        sa = rebound.Simulationarchive(filename)
        print(f"   ✅ STATUS: FILE SEHAT (Valid Binary)")
        
        # 2. Cek Jumlah Snapshot
        n_snap = len(sa)
        print(f"   📊 Jumlah Snapshot: {n_snap}")
        
        # 3. Cek Partikel (Menentukan jumlah clone)
        last_sim = sa[-1]
        n_particles = last_sim.N
        n_clones = n_particles - 11 # (Sun + 8 Planet + Moon + Asteroid = 11)
        print(f"   ☄️  Total Partikel : {n_particles}")
        print(f"   🔢  Deteksi Clone  : {n_clones} Clones")
        
        # 4. Cek Waktu Terakhir
        t_final = last_sim.t / (2 * 3.1415926535) # Convert ke tahun
        print(f"   ⏳ Waktu Terakhir : Tahun ke-({t_final:.1f})")

        # 5. Vonis
        if n_snap >= 50000:
            print("   🏆 KESIMPULAN: FILE LENGKAP & SIAP.")
        else:
            print("   ⚠️ KESIMPULAN: FILE BELUM SELESAI (Ketimpa/Stopped).")
            print("      Solusi: Perlu di-run ulang (Resume/Restart).")

    except Exception as e:
        print(f"   ❌ STATUS: FILE RUSAK/CORRUPT.")
        print(f"   Error: {e}")

print("="*40)
print("AUDIT FORENSIK SIMULASI ASTRO")
print("="*40)

bedah_file("data/processed/sim_forward.bin")
bedah_file("data/processed/sim_backward.bin")
print("\n" + "="*40)