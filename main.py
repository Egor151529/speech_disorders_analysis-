# from src.dataset import (
#     collect_dataset,
#     save_metadata,
#     print_statistics,
# )


# def main():

#     print("TORGO Dataset Analysis")
#     print("======================")

#     df = collect_dataset()

#     if df.empty:
#         print("Dataset is empty.")
#         return

#     save_metadata(df)
#     print_statistics(df)


# if __name__ == "__main__":
#     main()


# from src.dataset import (
#     collect_dataset,
#     save_metadata,
#     print_statistics,
# )

# from src.audio_quality import (
#     analyze_dataset_quality,
#     save_quality_report,
#     print_quality_statistics,
# )


# def main():

#     print("TORGO Dataset Analysis")
#     print("======================")

#     # Этап 1. Сбор метаданных
#     df = collect_dataset()

#     if df.empty:
#         print("Dataset is empty.")
#         return

#     save_metadata(df)
#     print_statistics(df)

#     # Этап 2. Анализ качества аудио
#     quality_df = analyze_dataset_quality(df)

#     save_quality_report(quality_df)
#     print_quality_statistics(quality_df)


# if __name__ == "__main__":
#     main()


from src.dataset import (
    collect_dataset,
    save_metadata,
    print_statistics,
)

from src.audio_quality import (
    analyze_dataset_quality,
    save_quality_report,
    print_quality_statistics,
)

from src.preprocessing import (
    preprocess_dataset,
    save_preprocessing_report,
    print_preprocessing_statistics,
)


def main():

    print("TORGO Dataset Analysis")
    print("======================")

    # Этап 1. Сбор метаданных
    df = collect_dataset()

    if df.empty:
        print("Dataset is empty.")
        return

    save_metadata(df)
    print_statistics(df)

    # Этап 2. Анализ качества
    quality_df = analyze_dataset_quality(df)

    save_quality_report(quality_df)
    print_quality_statistics(quality_df)

    # Этап 3. Предобработка аудио
    processed_df = preprocess_dataset(quality_df)

    save_preprocessing_report(processed_df)

    print_preprocessing_statistics(processed_df)


if __name__ == "__main__":
    main()