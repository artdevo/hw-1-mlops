from datetime import timedelta

import pendulum
import requests
from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.sdk import BaseHook, Param, dag, get_current_context, task

from batch_common import (
    business_date,
    digest,
    infer_batches,
    read,
    replace_day,
    save,
    validate_predictions,
    validate_rows,
)


@dag(
    dag_id="hw_basic_batch_inference",
    start_date=pendulum.datetime(2026, 9, 1, tz="Europe/Moscow"),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["homework", "basic"],
    default_args={
        "retries": 2,
        "retry_delay": timedelta(seconds=5),
        "execution_timeout": timedelta(minutes=2),
    },
    params={
        "business_date": Param("2026-09-01", type="string", format="date"),
        "batch_size": Param(32, type="integer", minimum=1, maximum=1000),
    },
)
def hw_basic_batch_inference():
    # extract  ->  (artifact ref)  ->  infer  ->  (artifact ref)  ->  publish

    @task
    def extract():
        # Определяем бизнес-дату из параметра
        ctx = get_current_context()
        day = business_date(
            ctx["params"].get("business_date"),
            ctx.get("data_interval_start"),
        )

        # Берём host из connection source_api
        host = BaseHook.get_connection("source_api").host.rstrip("/")

        # Загружаем дневную выборку
        data_resp = requests.get(f"{host}/basic/{day}.json", timeout=10)
        data_resp.raise_for_status()
        data = data_resp.json()
        if data["business_date"] != day:
            raise ValueError(f"business_date mismatch: expected {day}, got {data['business_date']}")

        # Загружаем модель и считаем sha256 от сырых байтов ответа
        model_resp = requests.get(f"{host}/models/v1.json", timeout=10)
        model_resp.raise_for_status()
        model_sha256 = digest(model_resp.content)

        # Сохраняем все в артефакт
        return save({
            "business_date": day,
            "rows": data["rows"],
            "model": model_resp.json(),
            "model_sha256": model_sha256,
        })

    @task(retries=0)  # ошибки данных детерминированы - повторы не нужны
    def infer(extract_ref):
        ctx = get_current_context()
        batch_size = ctx["params"]["batch_size"]

        data = read(extract_ref)
        validated = validate_rows(data["rows"], data["business_date"])
        predictions = infer_batches(validated, data["model"], batch_size)
        validate_predictions(predictions, [r["customer_id"] for r in validated])

        return save({
            "business_date": data["business_date"],
            "model_version": "v1",
            "predictions": predictions,
            "model_sha256": data["model_sha256"],
        })

    @task
    def publish(infer_ref):
        data = read(infer_ref)
        conn = PostgresHook(postgres_conn_id="warehouse").get_conn()
        try:
            # свежее соединение, никаких запросов до replace_day
            replace_day(
                conn,
                data["business_date"],
                data["model_version"],
                data["predictions"],
            )
        finally:
            conn.close()

        return {
            "business_date": data["business_date"],
            "model_version": data["model_version"],
            "rows": len(data["predictions"]),
        }

    # Зависимости создаются через передачу аргументов
    extract_ref = extract()
    infer_ref = infer(extract_ref)
    publish(infer_ref)


# Вызов DAGа
hw_basic_batch_inference()
