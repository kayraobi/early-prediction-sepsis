from physionet_sepsis.features import build_features, feature_groups
from physionet_sepsis.load import load_data, save, save_features
from physionet_sepsis.preprocess import split
from physionet_sepsis.report import report_missingness, summarize_all


def main():
    data = load_data()
    train, test = split(data)
    summarize_all(data, train, test)
    report_missingness(data)
    save(data, train, test)
    features_train = build_features(train)
    features_test = build_features(test)
    groups = feature_groups(features_train)
    save_features(features_train, features_test, groups)


if __name__ == "__main__":
    main()
