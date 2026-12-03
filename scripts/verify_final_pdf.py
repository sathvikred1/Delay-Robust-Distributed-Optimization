"""Check the final PDF mechanically; visual inspection is still required."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def verify(pdf):
    pdf=Path(pdf).resolve()
    info=subprocess.check_output(["pdfinfo",str(pdf)],text=True)
    pages=int(re.search(r"^Pages:\s+(\d+)",info,re.MULTILINE)[1])
    if shutil.which("pdffonts") and shutil.which("pdftotext"):
        fonts=subprocess.check_output(["pdffonts",str(pdf)],text=True)
        text=subprocess.check_output(["pdftotext",str(pdf),"-"],text=True)
        font_rows=[row for row in fonts.splitlines()[2:] if row.strip()]
        embedded=bool(font_rows) and all(row.split()[-5]=="yes" for row in font_rows)
        bitmap=any("Type 3" in row for row in font_rows)
    else:
        try:
            from pypdf import PdfReader
        except ImportError as error:
            raise RuntimeError("Install Poppler's pdffonts/pdftotext, or install pypdf for the font/text check") from error
        reader=PdfReader(pdf)
        text="\n".join(page.extract_text() for page in reader.pages)
        font_rows=[]
        visited=set()
        def inspect_resources(resources):
            resources=resources.get_object()
            for reference in resources.get("/Font",{}).get_object().values() if "/Font" in resources else []:
                font=reference.get_object()
                key=(getattr(reference,"idnum",None),str(font.get("/BaseFont")))
                if key in visited:
                    continue
                visited.add(key)
                descendants=font.get("/DescendantFonts")
                descendants=descendants.get_object() if descendants else [font]
                statuses=[]
                for child in descendants:
                    child=child.get_object()
                    descriptor=child.get("/FontDescriptor")
                    descriptor=descriptor.get_object() if descriptor else {}
                    streams=[descriptor.get(k) for k in ("/FontFile","/FontFile2","/FontFile3") if k in descriptor]
                    statuses.append(any(bool(s.get_object().get_data()) for s in streams))
                font_rows.append(dict(name=str(font.get("/BaseFont")),type=str(font.get("/Subtype")),embedded=all(statuses)))
            for reference in resources.get("/XObject",{}).get_object().values() if "/XObject" in resources else []:
                obj=reference.get_object()
                if "/Resources" in obj:
                    inspect_resources(obj["/Resources"])
        for page in reader.pages:
            inspect_resources(page["/Resources"])
        embedded=bool(font_rows) and all(row["embedded"] for row in font_rows)
        bitmap=any(row["type"]=="/Type3" for row in font_rows)
    normalized=" ".join(text.split())
    author1="Surya Teja Pulletikurthy"
    author2="Sathvik Reddy Musuku"
    errors=[]
    if not 6<=pages<=8:
        errors.append(f"Expected 6--8 pages, found {pages}")
    if not embedded or bitmap:
        errors.append("Missing embedded fonts or bitmap Type 3 fonts")
    if author1 not in normalized or author2 not in normalized or normalized.find(author1)>normalized.find(author2):
        errors.append("Incorrect author names/order")
    if "University of Georgia" not in normalized:
        errors.append("Missing supplied affiliation")
    compact_text=re.sub(r"\s+", "", normalized).lower()
    if compact_text.count("authorcontributions") != 1 or "We both contributed equally" not in normalized:
        errors.append("Missing, duplicated, or incorrect Author Contributions section")
    if compact_text.rfind("authorcontributions") > compact_text.rfind("references"):
        errors.append("Author Contributions must precede the bibliography")
    if re.search(r"\b(TODO|TBD|PLACEHOLDER)\b|\?\?",text):
        errors.append("Unresolved manuscript placeholder or reference")
    if "612 x 792 pts" not in info:
        errors.append("Expected US Letter IEEE conference pages")
    provenance=ROOT/"paper/build_provenance.json"
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [ROOT/"paper/main.tex",ROOT/"paper/references.bib",provenance]}
    report=dict(passed=not errors,pages=pages,pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
                manuscript_source_sha256=source_hashes,
                all_fonts_embedded=embedded,font_rows=font_rows,author_order_verified=not any("author" in e for e in errors),
                visual_inspection="Required separately: render and inspect every page",errors=errors)
    (pdf.parent/"pdf_verification.json").write_text(json.dumps(report,indent=2)+"\n")
    if errors:
        raise AssertionError(errors)
    print(json.dumps({k:v for k,v in report.items() if k!="font_rows"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf",default=str(ROOT/"paper/output/delay_robust_sgd_paper.pdf"))
    args=parser.parse_args()
    verify(args.pdf)
