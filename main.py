from utils.file_parser import extract_text

if __name__ == "__main__":
    print("TXT TEST:")
    print(extract_text("test/test.txt"))

    print("\nPDF TEST:")
    print(extract_text("test/sample.pdf"))

    print("\nDOCX TEST:")
    print(extract_text("test/sample.docx"))