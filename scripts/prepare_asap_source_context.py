"""Extract author-provided ASAP prompt material for local source-aware experiments."""
import argparse, hashlib, json
from pathlib import Path

from pypdf import PdfReader

FILES = [
  {
    "relative_path": "sources/Prompt-3.pdf",
    "source_blob_sha": "c32d3282025257bc1e23ffe036709d36eb83a475",
    "url": "https://github.com/lwsam/lwsam.github.io/blob/master/ASAP%2B%2B/Prompt%203.pdf"
  },
  {
    "relative_path": "sources/Prompt-4.pdf",
    "source_blob_sha": "07863704b4f908b0240a4489ea27c94e36d5e078",
    "url": "https://github.com/lwsam/lwsam.github.io/blob/master/ASAP%2B%2B/Prompt%204.pdf"
  },
  {
    "relative_path": "sources/Prompt-5.pdf",
    "source_blob_sha": "e29fc1f90d027271c1868e18f5141d8ec53f416b",
    "url": "https://github.com/lwsam/lwsam.github.io/blob/master/ASAP%2B%2B/Prompt%205.pdf"
  },
  {
    "relative_path": "sources/Prompt-6.pdf",
    "source_blob_sha": "11457efd9a08bf503728f963185ad6c022e4282f",
    "url": "https://github.com/lwsam/lwsam.github.io/blob/master/ASAP%2B%2B/Prompt%206.pdf"
  },
  {
    "relative_path": "guidelines/Prompt-1-Guidelines.pdf",
    "source_blob_sha": "39814095d967a57ee8af6237994930242d9e65dd",
    "url": "https://github.com/lwsam/lwsam.github.io/blob/master/ASAP%2B%2B/Prompt-1-Guidelines.pdf"
  },
  {
    "relative_path": "guidelines/Prompt-2-Guidelines.pdf",
    "source_blob_sha": "48fddd2ecdd2a0fbc5af33e3d6d247490a42b3e3",
    "url": "https://github.com/lwsam/lwsam.github.io/blob/master/ASAP%2B%2B/Prompt-2-Guidelines.pdf"
  },
  {
    "relative_path": "guidelines/Prompt-3-Guidelines.pdf",
    "source_blob_sha": "2463d170ce4cfb917e1e7debedfc6643d7c635d7",
    "url": "https://github.com/lwsam/lwsam.github.io/blob/master/ASAP%2B%2B/Prompt-3-Guidelines.pdf"
  },
  {
    "relative_path": "guidelines/Prompt-4-Guidelines.pdf",
    "source_blob_sha": "462a23aae92bbf6894c78321928d1bbeedbef3a6",
    "url": "https://github.com/lwsam/lwsam.github.io/blob/master/ASAP%2B%2B/Prompt-4-Guidelines.pdf"
  },
  {
    "relative_path": "guidelines/Prompt-5-Guidelines.pdf",
    "source_blob_sha": "086ceb21c960ef5917610973eb9114ade71a5a3d",
    "url": "https://github.com/lwsam/lwsam.github.io/blob/master/ASAP%2B%2B/Prompt-5-Guidelines.pdf"
  },
  {
    "relative_path": "guidelines/Prompt-6-Guidelines.pdf",
    "source_blob_sha": "ea84e2a981fd3b2038979d29c3c580f74b33c192",
    "url": "https://github.com/lwsam/lwsam.github.io/blob/master/ASAP%2B%2B/Prompt-6-Guidelines.pdf"
  }
]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("data/external/asap-plus-plus"))
    p.add_argument("--out",type=Path,default=Path("data/external/asap-plus-plus/context"))
    args=p.parse_args()
    if args.out.exists():raise FileExistsError("Choose a new output directory")
    docs=[]
    for item in FILES:
        path=args.root/item["relative_path"];raw=path.read_bytes()
        blob=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
        if blob!=item["source_blob_sha"]:raise ValueError(f"Author blob mismatch: {path}")
        pdf=PdfReader(path);pages=[(page.extract_text() or "").strip() for page in pdf.pages]
        text="\n\n\f\n\n".join(pages)+"\n"
        dest=Path(item["relative_path"]).parent/(path.stem+".txt")
        docs.append((dest,text,{**item,"pdf_sha256":hashlib.sha256(raw).hexdigest(),
                    "pages":len(pages),"page_character_counts":[len(s) for s in pages],
                    "extracted_relative_path":str(dest).replace("\\","/"),
                    "extracted_text_sha256":hashlib.sha256(text.encode()).hexdigest(),
                    "needs_manual_check":any(len(s)<50 for s in pages)}))
    args.out.mkdir(parents=True)
    for dest,text,meta in docs:
        target=args.out/dest;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("x",encoding="utf-8",newline="\n") as f:f.write(text)
        print(meta["relative_path"],"pages",meta["pages"],"chars",sum(meta["page_character_counts"]),"blob verified; needs visual check",meta["needs_manual_check"])
    (args.out/"provenance.json").write_text(json.dumps({"source":"ASAP++ author files; local research context, not model evidence scores or redistributed corpus",
                                                    "documents":[m for _,_,m in docs]},indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
