# mail-spam-api

Микросервис фильтрации спама и фишинга для почтового шлюза (FastAPI + scikit-learn + Docker).

## Сборка и запуск в Docker

```bash
docker build -t mail-spam-api:1.0 .
docker run -d --name mail-spam-svc --restart unless-stopped -p 8000:8000 mail-spam-api:1.0
```

## Проверка работы

Проверка состояния:
```bash
curl http://localhost:8000/health
```

Тестовый запрос классификации:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"subject\":\"Urgent verify bank account\",\"body\":\"Click link now to claim free prize and confirm password\",\"spf_pass\":0,\"dkim_pass\":0,\"num_links\":5,\"has_suspicious_attachment\":1}"
```

Логи контейнера и документация:
- Логи: `docker logs -f mail-spam-svc`
- Swagger UI: `http://localhost:8000/docs`
