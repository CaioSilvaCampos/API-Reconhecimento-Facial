# Face Recognition API

> API Django para detecção e reconhecimento facial usando modelos ONNX.

## Visão geral
- Projeto Django que expõe endpoints para detectar e reconhecer faces.
- Modelos ONNX usados para detecção/representação estão em `faces/models`.
- Encodings/artefatos salvos em `media/faces`.

## Conteúdo principal
- `core/` : configurações do Django, rotas principais e WSGI.
- `faces/` : app principal — modelos, serviços, views, serializers e rotas.
- `faces/models/` : modelos ONNX (ex.: `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx`).
- `media/faces/` : encodings gerados (.npy).
- `Dockerfile`, `docker-compose.yml` : para rodar em container.

## Requisitos
- Python 3.8+ (recomendado)
- pip
- Docker & Docker Compose (opcional)

## Instalação e execução local (sem Docker)

1. Crie e ative um ambiente virtual:

```bash
python -m venv .venv
source .venv/bin/activate    # Linux / macOS
.venv\\Scripts\\Activate.ps1  # Windows PowerShell
```

2. Instale dependências:

```bash
pip install -r requirements.txt
```

3. Aplique migrations e rode o servidor de desenvolvimento:

```bash
python manage.py migrate
python manage.py runserver
```

4. (Opcional) Crie um superusuário:

```bash
python manage.py createsuperuser
```

## Executando com Docker

1. Subir containers:

```bash
docker compose up -d
```

2. Ver logs (se necessário):

```bash
docker compose logs -f
```

Há também um `run.bat` para facilitar execução no Windows.

## Testes

Rodar testes do Django:

```bash
python manage.py test
```

Ou usar `pytest` se preferir:

```bash
python -m pytest
```

## Endpoints principais
- Consulte `faces/urls.py` e `core/urls.py` para rotas expostas.
- As views e a lógica de reconhecimento estão em `faces/views.py` e `faces/services.py`.

## Dados e modelos
- Os modelos ONNX ficam em `faces/models/`.
- Encodings das faces (numpy) ficam em `media/faces/` e são usados pelo serviço de reconhecimento.

## Observações
- Verifique `core/settings.py` para configurações adicionais e variáveis de ambiente (ex.: `DEBUG`, `DATABASES`).
- Ao adicionar novos encodings, salve-os em `media/faces/` com o formato `.npy`.

## Contato
Para dúvidas ou melhorias, abra uma issue ou contate o mantenedor do projeto.
