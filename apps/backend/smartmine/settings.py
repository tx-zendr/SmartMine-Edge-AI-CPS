"""
Django settings for SmartMine Edge AI-CPS Platform.
"""

import os
import sys
from pathlib import Path
from django.core.exceptions import ImproperlyConfigured
from django.core.management.utils import get_random_secret_key

# BASE_DIR is apps/backend; REPO_ROOT is SmartMine-Edge-AI-CPS
BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.env_config import is_placeholder_secret, load_repo_env, resolve_env_path

load_repo_env(REPO_ROOT)

# Configurable asset locations with repository-relative defaults
MODELS_DIR = resolve_env_path('SMARTMINE_MODELS_DIR', REPO_ROOT / 'models', REPO_ROOT)
DATASETS_DIR = resolve_env_path('SMARTMINE_DATASETS_DIR', REPO_ROOT / 'data', REPO_ROOT)
REPORTS_DIR = resolve_env_path('SMARTMINE_REPORTS_DIR', REPO_ROOT / 'reports', REPO_ROOT)
TRAINED_MODELS_DIR = MODELS_DIR

# SECURITY WARNING: keep the secret key used in production secret!
DEBUG = os.environ.get('DJANGO_DEBUG', 'True').lower() in ('true', '1', 'yes')
_env_secret = os.environ.get('DJANGO_SECRET_KEY', '').strip()
if _env_secret:
    if not DEBUG and is_placeholder_secret(_env_secret):
        raise ImproperlyConfigured(
            'DJANGO_SECRET_KEY must not use a placeholder or short (<16 char) value when DJANGO_DEBUG is False.'
        )
    SECRET_KEY = _env_secret
elif DEBUG:
    SECRET_KEY = get_random_secret_key()
else:
    raise ImproperlyConfigured('DJANGO_SECRET_KEY must be configured when DJANGO_DEBUG is False.')

# Loopback-only by default outside debug mode (require explicit production hosts/TLS review)
_raw_hosts = os.environ.get('DJANGO_ALLOWED_HOSTS', 'localhost,127.0.0.1')
ALLOWED_HOSTS = ['*'] if DEBUG else [h.strip() for h in _raw_hosts.split(',') if h.strip()]
X_FRAME_OPTIONS = 'DENY'
SECURE_CONTENT_TYPE_NOSNIFF = True
SESSION_COOKIE_HTTPONLY = True
CSRF_COOKIE_HTTPONLY = True

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'django.contrib.humanize',

    # Custom SmartMine Edge AI-CPS Apps
    'apps.core',
    'apps.pm',
    'apps.energy',
    'apps.resource_opt',
    'apps.workorders',
    'apps.accounts',
    'apps.api',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'smartmine.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [
            REPO_ROOT / 'apps' / 'frontend' / 'templates',
            BASE_DIR / 'templates',
        ],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
                'apps.core.context_processors.global_context',
            ],
        },
    },
]

WSGI_APPLICATION = 'smartmine.wsgi.application'

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': resolve_env_path('SMARTMINE_DB_PATH', BASE_DIR / 'db.sqlite3', REPO_ROOT),
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator', 'OPTIONS': {'min_length': 6}},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True

STATIC_URL = '/static/'
_STATIC_CANDIDATES = [
    REPO_ROOT / 'apps' / 'frontend' / 'static',
    BASE_DIR / 'static',
]
STATICFILES_DIRS = [p for p in _STATIC_CANDIDATES if p.exists()]
STATIC_ROOT = BASE_DIR / 'staticfiles'

MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

LOGIN_URL = 'login'
LOGIN_REDIRECT_URL = 'home'
LOGOUT_REDIRECT_URL = 'home'

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
