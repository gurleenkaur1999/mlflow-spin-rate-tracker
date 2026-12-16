import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")

client = mlflow.MlflowClient()

client.set_registered_model_alias("spin_rate_model", "champion", 2)

print(client.get_model_version_by_alias("spin_rate_model", "champion").version)