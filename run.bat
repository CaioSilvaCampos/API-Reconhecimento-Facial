@echo off
set DJANGO_SECRET_KEY=dev-secret-key
set DEBUG=True
set ALLOWED_HOSTS=localhost,127.0.0.1

echo Iniciando API em http://localhost:8000
echo Pressione CTRL+C para parar

python manage.py runserver
