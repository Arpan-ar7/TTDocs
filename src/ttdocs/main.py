from ttdocs.pipeline import TTDocsPipeline


def main():
    print("Loading TTDocs...")
    pipeline = TTDocsPipeline()
    print("Ready! Ask about CUDA. Type 'exit' to stop.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            break
        if not question:
            continue

        try:
            print("\nTTDocs:", pipeline.run(question))
        except Exception as e:
            print("\nSomething went wrong:", e)


if __name__ == "__main__":
    main()