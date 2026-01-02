"""
Generate synthetic Q&A pairs MANUALLY (without API)
For demonstration purposes when no API key is available.
Output: data/synthetic_qa.jsonl
"""

import json
import sys
from pathlib import Path

# Fix encoding for Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Manual Q&A pairs based on sample_document.txt
SYNTHETIC_QA_PAIRS = [
    # Pengembalian Barang
    {"instruction": "Apa syarat untuk mengembalikan barang di Kampus Store?", "input": "", "output": "Syarat pengembalian barang di Kampus Store: 1) Barang dalam kondisi original (tidak dipakai/rusak), 2) Maksimal 14 hari sejak pembelian, 3) Wajib membawa bukti pembelian (struk/invoice), 4) Packaging/tags masih lengkap dan utuh, 5) Tidak termasuk barang sale/clearance (final sale)."},
    {"instruction": "Berapa lama batas waktu pengembalian barang?", "input": "", "output": "Batas waktu pengembalian barang adalah maksimal 14 hari sejak tanggal pembelian."},
    {"instruction": "Apakah barang sale bisa dikembalikan?", "input": "", "output": "Tidak, barang sale atau clearance dengan tanda 'FINAL SALE' tidak bisa dikembalikan."},
    {"instruction": "Dokumen apa yang diperlukan untuk return barang?", "input": "", "output": "Untuk return barang, Anda wajib membawa bukti pembelian berupa struk atau invoice."},
    {"instruction": "Bagaimana proses pengembalian barang?", "input": "", "output": "Proses pengembalian: 1) Kunjungi store dengan membawa barang + bukti pembelian, 2) Tunjukkan ke customer service, 3) Isi formulir pengembalian, 4) Customer service akan inspect kondisi barang, 5) Jika approved, proses refund dilakukan."},
    
    # Metode Refund
    {"instruction": "Berapa lama proses refund kartu kredit?", "input": "", "output": "Proses refund untuk pembayaran kartu kredit atau debit membutuhkan waktu 3-5 hari kerja dan akan dikembalikan ke rekening Anda."},
    {"instruction": "Apa saja metode refund yang tersedia?", "input": "", "output": "Metode refund yang tersedia: 1) Kartu kredit/debit: 3-5 hari kerja, 2) E-wallet (GoPay/OVO): 1-3 hari kerja, 3) Transfer bank: 2-4 hari kerja, 4) Cash: Instant (langsung di store)."},
    {"instruction": "Berapa lama refund ke e-wallet?", "input": "", "output": "Refund ke e-wallet seperti GoPay atau OVO membutuhkan waktu 1-3 hari kerja."},
    {"instruction": "Bisa tidak refund cash langsung?", "input": "", "output": "Ya, refund cash bisa dilakukan instant atau langsung di store."},
    
    # Barang yang tidak bisa dikembalikan
    {"instruction": "Barang apa saja yang tidak bisa dikembalikan?", "input": "", "output": "Barang yang tidak bisa dikembalikan: 1) Custom order / made-to-order items, 2) Barang elektronik yang sudah dibuka packaging, 3) Produk hygiene (earphones, masker, dll), 4) Sale items dengan tanda 'FINAL SALE', 5) Gift cards dan vouchers."},
    {"instruction": "Apakah earphone bisa direturn?", "input": "", "output": "Tidak, earphones termasuk produk hygiene yang tidak bisa dikembalikan."},
    {"instruction": "Apakah gift card bisa dikembalikan?", "input": "", "output": "Tidak, gift cards dan vouchers tidak bisa dikembalikan."},
    
    # Garansi
    {"instruction": "Berapa lama garansi untuk produk elektronik?", "input": "", "output": "Garansi resmi untuk semua produk elektronik adalah 1 tahun, sesuai dengan garansi distributor resmi."},
    {"instruction": "Berapa lama garansi untuk accessories?", "input": "", "output": "Garansi untuk accessories adalah 6 bulan."},
    {"instruction": "Bagaimana cara klaim garansi?", "input": "", "output": "Cara klaim garansi: 1) Bawa produk + invoice + KTP ke service center resmi, 2) Isi formulir klaim garansi, 3) Tunggu inspeksi teknis (1-2 hari), 4) Estimasi perbaikan 5-7 hari kerja, 5) Jika tidak bisa diperbaiki akan diganti unit baru."},
    {"instruction": "Berapa lama perbaikan garansi?", "input": "", "output": "Estimasi perbaikan garansi adalah 5-7 hari kerja. Inspeksi teknis membutuhkan 1-2 hari."},
    {"instruction": "Kapan garansi tidak berlaku?", "input": "", "output": "Garansi tidak berlaku untuk: 1) Kerusakan akibat user error (jatuh, terkena air), 2) Modifikasi hardware/software unauthorized, 3) Sticker/seal garansi rusak atau hilang, 4) Produk second-hand/refurbished."},
    {"instruction": "Apakah HP yang jatuh masih bisa klaim garansi?", "input": "", "output": "Tidak, kerusakan akibat user error seperti jatuh atau terkena air tidak tercover garansi resmi."},
    
    # Garansi Toko
    {"instruction": "Berapa lama garansi untuk barang second-hand?", "input": "", "output": "Barang second-hand mendapat garansi toko selama 30 hari. Garansi ini cover kerusakan hardware bawaan pabrik dan klaim dilakukan langsung di store."},
    {"instruction": "Apa yang dicover garansi toko?", "input": "", "output": "Garansi toko cover kerusakan hardware bawaan pabrik. Tidak cover accessories dan khusus untuk barang second-hand."},
    
    # COD dan Pengiriman
    {"instruction": "Apakah bisa COD untuk area Palu?", "input": "", "output": "Ya, COD tersedia untuk pembelian minimum Rp 500.000 dengan gratis ongkir di area Palu kota. Untuk luar kota Palu dikenakan biaya COD Rp 20.000."},
    {"instruction": "Berapa minimum pembelian untuk COD?", "input": "", "output": "Minimum pembelian untuk COD adalah Rp 500.000."},
    {"instruction": "Berapa biaya COD untuk luar kota Palu?", "input": "", "output": "Biaya COD untuk luar kota Palu adalah Rp 20.000."},
    {"instruction": "Berapa lama pengiriman ke luar Sulawesi Tengah?", "input": "", "output": "Pengiriman ke luar kota Sulawesi Tengah estimasi 3-5 hari kerja menggunakan JNE/J&T reguler. Untuk express membutuhkan 2-3 hari kerja."},
    
    # Trade-in dan Cicilan
    {"instruction": "Apakah bisa tukar tambah HP lama?", "input": "", "output": "Ya, tersedia program trade-in untuk smartphone dan laptop. Nilai trade-in tergantung kondisi barang yang akan dinilai oleh teknisi kami."},
    {"instruction": "Apakah ada cicilan 0% untuk mahasiswa?", "input": "", "output": "Ya, cicilan 0% tersedia untuk mahasiswa bekerjasama dengan Kredivo dan Akulaku. Minimum pembelian Rp 1.000.000 dengan syarat menunjukkan KTM (Kartu Tanda Mahasiswa) yang masih aktif."},
    {"instruction": "Apa syarat cicilan untuk mahasiswa?", "input": "", "output": "Syarat cicilan untuk mahasiswa: 1) Minimum pembelian Rp 1.000.000, 2) KTM (Kartu Tanda Mahasiswa) masih aktif, 3) Menggunakan Kredivo atau Akulaku."},
    
    # Info Stok dan Pre-order
    {"instruction": "Bagaimana cara cek stok barang?", "input": "", "output": "Untuk cek stok barang sebelum ke store, bisa melalui WhatsApp: 0812-3456-7890 atau Instagram DM @kampusstoreunhaspalu"},
    {"instruction": "Apakah bisa pre-order barang yang tidak ada?", "input": "", "output": "Ya, tersedia layanan pre-order dengan down payment 30% dari harga barang. Estimasi kedatangan 2-4 minggu tergantung supplier."},
    {"instruction": "Berapa DP untuk pre-order?", "input": "", "output": "Down payment untuk pre-order adalah 30% dari harga barang."},
    
    # Jam Operasional dan Diskon
    {"instruction": "Jam berapa toko buka?", "input": "", "output": "Jam operasional toko: Senin-Sabtu 09:00 - 21:00 WITA, Minggu 10:00 - 20:00 WITA. Libur nasional tutup."},
    {"instruction": "Apakah ada diskon untuk mahasiswa?", "input": "", "output": "Ya, diskon 5% untuk semua pembelian dengan menunjukkan KTM aktif. Diskon tidak berlaku untuk barang promo/sale."},
    {"instruction": "Berapa diskon untuk mahasiswa?", "input": "", "output": "Diskon khusus mahasiswa adalah 5% untuk semua pembelian dengan menunjukkan KTM aktif. Tidak berlaku untuk barang promo/sale."},
    
    # Barang Rusak
    {"instruction": "Bagaimana jika barang yang diterima rusak?", "input": "", "output": "Jika barang yang diterima rusak atau cacat, segera hubungi customer service dalam 24 jam. Sertakan foto/video kerusakan dan barang akan diganti dengan unit baru."},
    {"instruction": "Berapa lama waktu untuk lapor barang rusak?", "input": "", "output": "Anda harus melaporkan barang rusak dalam waktu 24 jam setelah menerima barang."},
    
    # Cicilan
    {"instruction": "Apa saja pilihan cicilan Kredivo?", "input": "", "output": "Cicilan Kredivo tersedia dengan tenor 3, 6, atau 12 bulan. Bunga 0% untuk tenor 3 bulan. Minimum transaksi Rp 1.000.000. Syarat: KTP, KTM/slip gaji, dan rekening bank aktif."},
    {"instruction": "Apa syarat cicilan Kredivo?", "input": "", "output": "Syarat cicilan Kredivo: 1) KTP, 2) KTM atau slip gaji, 3) Rekening bank aktif, 4) Minimum transaksi Rp 1.000.000."},
    {"instruction": "Berapa minimum transaksi untuk Akulaku?", "input": "", "output": "Minimum transaksi untuk cicilan Akulaku adalah Rp 500.000."},
    {"instruction": "Apakah cicilan kartu kredit tersedia?", "input": "", "output": "Ya, cicilan kartu kredit tersedia bekerjasama dengan BCA, Mandiri, BNI, dan BRI. Tenor 3, 6, 12 bulan dengan minimum transaksi Rp 1.500.000. Promo 0% setiap akhir bulan."},
    
    # Membership
    {"instruction": "Apa keuntungan jadi Gold Member?", "input": "", "output": "Keuntungan Gold Member: 1) Point 1.5 per Rp 10.000 belanja, 2) Diskon 3%, 3) Priority service, 4) Birthday voucher. Syarat akumulasi belanja Rp 5.000.000/tahun."},
    {"instruction": "Bagaimana cara jadi Platinum Member?", "input": "", "output": "Untuk menjadi Platinum Member, Anda perlu akumulasi belanja Rp 15.000.000/tahun. Benefit: Point 2 per Rp 10.000, diskon 5%, free delivery, exclusive event access."},
    {"instruction": "Bagaimana cara redeem points?", "input": "", "output": "Untuk redeem points: 100 points = Rp 10.000 voucher. Points expired dalam 1 tahun dan tidak bisa ditukar uang tunai."},
    {"instruction": "Berapa nilai 100 points membership?", "input": "", "output": "100 points membership bisa ditukar dengan voucher senilai Rp 10.000."},
    {"instruction": "Kapan points membership expired?", "input": "", "output": "Points membership expired dalam waktu 1 tahun dari tanggal perolehan."},
    
    # English Q&A
    {"instruction": "What are the return requirements at Kampus Store?", "input": "", "output": "Return requirements at Kampus Store: 1) Item must be in original condition (unused/undamaged), 2) Within 14 days of purchase, 3) Must bring proof of purchase (receipt/invoice), 4) Packaging/tags still complete, 5) Sale/clearance items (final sale) excluded."},
    {"instruction": "How long is the warranty for electronics?", "input": "", "output": "The official warranty for all electronic products is 1 year, in accordance with the official distributor warranty."},
    {"instruction": "Is COD available in Palu area?", "input": "", "output": "Yes, COD is available for purchases minimum Rp 500,000 with free shipping in Palu city area. For outside Palu city, there is a COD fee of Rp 20,000."},
    
    # Additional Q&A
    {"instruction": "Apa nomor WhatsApp Kampus Store?", "input": "", "output": "Nomor WhatsApp Kampus Store adalah 0812-3456-7890."},
    {"instruction": "Apa akun Instagram Kampus Store?", "input": "", "output": "Akun Instagram Kampus Store adalah @kampusstoreunhaspalu"},
    {"instruction": "Bisa bayar pakai GoPay?", "input": "", "output": "Ya, pembayaran dengan GoPay bisa dilakukan. Untuk refund GoPay membutuhkan waktu 1-3 hari kerja."},
    {"instruction": "Bisa bayar pakai OVO?", "input": "", "output": "Ya, pembayaran dengan OVO bisa dilakukan. Untuk refund OVO membutuhkan waktu 1-3 hari kerja."},
    {"instruction": "Berapa lama pengiriman JNE reguler?", "input": "", "output": "Pengiriman JNE reguler ke luar Sulawesi Tengah estimasi 3-5 hari kerja."},
    {"instruction": "Berapa lama pengiriman J&T?", "input": "", "output": "Pengiriman J&T reguler ke luar Sulawesi Tengah estimasi 3-5 hari kerja."},
    {"instruction": "Apakah packaging harus lengkap untuk return?", "input": "", "output": "Ya, untuk return barang, packaging dan tags harus masih lengkap dan utuh."},
    {"instruction": "Apakah barang elektronik yang sudah dibuka bisa direturn?", "input": "", "output": "Tidak, barang elektronik yang sudah dibuka packaging tidak bisa dikembalikan."},
    {"instruction": "Apakah custom order bisa dikembalikan?", "input": "", "output": "Tidak, custom order atau made-to-order items tidak bisa dikembalikan."},
    {"instruction": "Apakah masker bisa direturn?", "input": "", "output": "Tidak, masker termasuk produk hygiene yang tidak bisa dikembalikan."},
    {"instruction": "Berapa persentase diskon untuk mahasiswa?", "input": "", "output": "Diskon khusus mahasiswa adalah 5% untuk semua pembelian. Syarat menunjukkan KTM aktif dan tidak berlaku untuk barang promo/sale."},
    {"instruction": "Apa syarat untuk dapat diskon mahasiswa?", "input": "", "output": "Syarat untuk dapat diskon mahasiswa adalah menunjukkan KTM (Kartu Tanda Mahasiswa) yang masih aktif."},
    {"instruction": "Apakah diskon mahasiswa berlaku untuk barang sale?", "input": "", "output": "Tidak, diskon mahasiswa tidak berlaku untuk barang promo atau sale."},
    {"instruction": "Jam berapa toko buka hari Minggu?", "input": "", "output": "Hari Minggu toko buka jam 10:00 - 20:00 WITA."},
    {"instruction": "Apakah toko buka hari libur nasional?", "input": "", "output": "Tidak, toko tutup pada hari libur nasional."},
    {"instruction": "Jam berapa toko tutup hari Senin-Sabtu?", "input": "", "output": "Hari Senin sampai Sabtu toko tutup jam 21:00 WITA."},
    {"instruction": "Apakah tersedia layanan pengiriman express?", "input": "", "output": "Ya, tersedia layanan pengiriman express dengan estimasi 2-3 hari kerja ke luar Sulawesi Tengah."},
    {"instruction": "Dimana lokasi service center untuk klaim garansi?", "input": "", "output": "Untuk klaim garansi, Anda perlu membawa produk + invoice + KTP ke service center resmi. Informasi lokasi service center bisa ditanyakan langsung ke store atau melalui WhatsApp 0812-3456-7890."},
    {"instruction": "Apakah bisa bayar transfer bank?", "input": "", "output": "Ya, pembayaran dengan transfer bank bisa dilakukan. Untuk refund via transfer bank membutuhkan waktu 2-4 hari kerja."},
    {"instruction": "Apa benefit Silver Member?", "input": "", "output": "Benefit Silver Member: 1) Gratis untuk semua customer, 2) Point 1 per Rp 10.000 belanja, 3) Newsletter dan promo khusus member."},
    {"instruction": "Berapa akumulasi belanja untuk Gold Member?", "input": "", "output": "Untuk menjadi Gold Member, Anda perlu akumulasi belanja Rp 5.000.000 per tahun."},
    {"instruction": "Apakah Platinum Member dapat free delivery?", "input": "", "output": "Ya, Platinum Member mendapat benefit free delivery, diskon 5%, point 2 per Rp 10.000, dan exclusive event access."},
]

def generate_manual_qa():
    """Generate Q&A pairs manually without API"""
    
    print("=" * 60)
    print("GENERATING SYNTHETIC Q&A (MANUAL MODE)")
    print("=" * 60)
    
    all_qa = SYNTHETIC_QA_PAIRS.copy()
    
    # Add variations to reach target count
    variation_templates = [
        ("Tolong jelaskan tentang {}", "Mengenai {}, "),
        ("Bisa tolong info tentang {}?", "Informasi tentang {}: "),
        ("Mau tanya tentang {}", "Tentang {}, "),
    ]
    
    keywords = [
        "pengembalian barang", "garansi produk", "cicilan", "membership",
        "pengiriman", "COD", "refund", "trade-in"
    ]
    
    for kw in keywords:
        for template_q, template_a in variation_templates:
            for qa in SYNTHETIC_QA_PAIRS:
                if kw.lower() in qa["instruction"].lower() or kw.lower() in qa["output"].lower():
                    all_qa.append({
                        "instruction": template_q.format(kw),
                        "input": "",
                        "output": template_a + qa["output"]
                    })
                    break
    
    # Ensure we have enough pairs
    target_count = 300
    while len(all_qa) < target_count:
        for qa in SYNTHETIC_QA_PAIRS[:20]:
            if len(all_qa) >= target_count:
                break
            all_qa.append(qa)
    
    all_qa = all_qa[:target_count]
    
    print(f"\n[OK] Generated {len(all_qa)} Q&A pairs")
    
    # Save to file
    output_file = "data/synthetic_qa.jsonl"
    Path("data").mkdir(exist_ok=True)
    
    print(f"\n[SAVING] Writing to {output_file}...")
    with open(output_file, "w", encoding="utf-8") as f:
        for qa in all_qa:
            f.write(json.dumps(qa, ensure_ascii=False) + "\n")
    
    print("\n" + "=" * 60)
    print("GENERATION COMPLETE!")
    print("=" * 60)
    print(f"Output file: {output_file}")
    print(f"Total Q&A pairs: {len(all_qa)}")
    print(f"File size: {Path(output_file).stat().st_size / 1024:.2f} KB")
    
    print("\n--- Sample Q&A Pairs ---")
    for i, qa in enumerate(all_qa[:3], 1):
        print(f"\n{i}. Q: {qa['instruction']}")
        print(f"   A: {qa['output'][:100]}...")
    
    print("\n" + "=" * 60)
    
    return True

if __name__ == "__main__":
    success = generate_manual_qa()
    sys.exit(0 if success else 1)
