from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
import yaml

MODEL = "ai4i-failure-model"


def metrics_of(client, mv):
    return client.get_run(mv.run_id).data.metrics


def main():
    load_dotenv()
    with open("params.yaml") as f:
        min_gain = yaml.safe_load(f)["gate"]["min_gain"]
    client = MlflowClient()

    champion = client.get_model_version_by_alias(MODEL, "champion")
    versions = client.search_model_versions(f"name='{MODEL}'")
    challenger = max(versions, key=lambda v: int(v.version))

    if challenger.version == champion.version:
        print(f"Champion is v{champion.version} and it is the latest version: nothing to do.")
        return

    m_champ, m_chal = metrics_of(client, champion), metrics_of(client, challenger)
    pr_champ, pr_chal = m_champ["pr_auc_mean"], m_chal["pr_auc_mean"]
    gain = pr_chal - pr_champ
    print(
        f"champion   v{champion.version}: PR-AUC {pr_champ:.4f} | Brier {m_champ.get('brier_mean')}"
    )
    print(
        f"challenger v{challenger.version}: PR-AUC {pr_chal:.4f} | Brier {m_chal.get('brier_mean')}"
    )
    print(f"gain = {gain:+.4f} (min_gain = {min_gain})")

    promote = False
    if gain >= min_gain:
        promote, why = True, "PR-AUC gain above the margin"
    elif gain > -min_gain:
        b_champ, b_chal = m_champ.get("brier_mean"), m_chal.get("brier_mean")
        if b_champ is not None and b_chal is not None and b_chal < b_champ:
            promote, why = True, "PR-AUC within margin, lower Brier"
        else:
            why = "PR-AUC within margin and no better Brier to compare"
    else:
        why = "challenger is worse beyond the margin"

    if promote:
        client.set_registered_model_alias(MODEL, "champion", challenger.version)
        print(f"PROMOTED: champion is now v{challenger.version} ({why})")
    else:
        print(f"KEPT: champion stays v{champion.version} ({why})")


if __name__ == "__main__":
    main()
