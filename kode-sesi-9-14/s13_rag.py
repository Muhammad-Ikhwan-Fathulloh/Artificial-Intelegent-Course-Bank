from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

dokumen = [
 "Mahasiswa wajib hadir minimal 75% pertemuan untuk dapat mengikuti UAS.",
 "Pembayaran UKT dapat dicicil dua kali dengan mengajukan permohonan ke bagian keuangan.",
 "Cuti akademik maksimal dua semester berturut-turut dan diajukan sebelum perkuliahan dimulai.",
 "Perpustakaan buka Senin sampai Jumat pukul 08.00-16.00, Sabtu pukul 08.00-12.00.",
 "Nilai C ke bawah pada mata kuliah wajib dapat diperbaiki melalui semester pendek.",
]
tanya = "Bagaimana cara mencicil UKT?"

vec = TfidfVectorizer().fit(dokumen + [tanya])
skor = cosine_similarity(vec.transform([tanya]), vec.transform(dokumen))[0]
top = [i for i in skor.argsort()[::-1][:2] if skor[i] > 0.05]   # top-2, buang yang tidak relevan
for i in top: print(f"skor {skor[i]:.2f} | {dokumen[i]}")

konteks = "\n".join(f"- {dokumen[i]}" for i in top)
prompt = f"Jawab hanya berdasarkan konteks. Jika tidak ada, katakan tidak tahu.\n\nKonteks:\n{konteks}\n\nPertanyaan: {tanya}"
print("\n=== PROMPT YANG DIKIRIM KE LLM ===\n" + prompt)
