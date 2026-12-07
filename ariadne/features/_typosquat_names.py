"""Built-in reference list for ``typosquat``: ~450 widely used PyPI distribution names.

The list is static (no network): heavily downloaded packages plus common frameworks and tools,
the names attackers most often imitate. ``KNOWN_REAL`` holds real, established packages whose
names are close to an entry, so they are never reported as look-alikes.
Names are stored PEP 503-normalised (lowercase, ``-`` separators).
"""
from __future__ import annotations

_RAW: tuple[str, ...] = (
    # packaging / build
    "pip", "setuptools", "wheel", "packaging", "virtualenv", "pipenv", "poetry", "poetry-core", "hatchling",
    "flit-core", "build", "twine", "pkginfo", "pip-tools", "distlib", "filelock", "platformdirs", "importlib-metadata",
    "importlib-resources", "zipp", "tomli", "tomlkit", "toml", "setuptools-scm", "cython", "pybind11", "nox", "tox",
    "pyproject-hooks", "scikit-build", "maturin", "meson", "ninja", "cmake", "editables", "pathspec", "trove-classifiers",
    # http / networking
    "requests", "urllib3", "certifi", "idna", "charset-normalizer", "chardet", "httpx", "httpcore", "h11", "h2",
    "aiohttp", "aiosignal", "frozenlist", "multidict", "yarl", "async-timeout", "requests-oauthlib", "oauthlib",
    "requests-toolbelt", "websocket-client", "websockets", "pysocks", "httplib2", "urllib3-secure-extra", "grpcio",
    "grpcio-tools", "grpcio-status", "paramiko", "pycurl", "dnspython", "netaddr", "netifaces", "tornado", "twisted",
    "gevent", "greenlet", "eventlet", "uvloop", "anyio", "sniffio", "trio", "httptools", "requests-mock", "responses",
    "respx",
    # cloud sdks
    "boto3", "botocore", "s3transfer", "awscli", "aiobotocore", "s3fs", "fsspec", "gcsfs", "google-api-core",
    "google-auth", "google-auth-oauthlib", "google-cloud-storage", "google-cloud-core", "google-cloud-bigquery",
    "google-api-python-client", "googleapis-common-protos", "protobuf", "proto-plus", "azure-core", "azure-storage-blob",
    "azure-identity", "msal", "msrest", "adal", "kubernetes", "docker", "openstacksdk", "pulumi", "ansible",
    "ansible-core", "salt", "fabric", "invoke", "simple-salesforce",
    # crypto / auth
    "cryptography", "cffi", "pycparser", "pyopenssl", "pyjwt", "jwcrypto", "python-jose", "bcrypt", "passlib",
    "pynacl", "rsa", "pyasn1", "pyasn1-modules", "ecdsa", "pycryptodome", "pycryptodomex", "itsdangerous", "argon2-cffi",
    "keyring", "secretstorage", "jeepney", "oscrypto", "certvalidator",
    # data / science
    "numpy", "pandas", "scipy", "matplotlib", "seaborn", "plotly", "scikit-learn", "scikit-image", "statsmodels",
    "sympy", "networkx", "numba", "llvmlite", "pyarrow", "polars", "dask", "distributed", "xarray", "h5py", "tables",
    "openpyxl", "xlrd", "xlsxwriter", "xlwt", "et-xmlfile", "tabulate", "pillow", "opencv-python",
    "opencv-python-headless", "imageio", "kiwisolver", "cycler", "fonttools", "contourpy", "pyparsing", "joblib",
    "threadpoolctl", "tqdm", "bokeh", "altair", "pydeck", "shapely", "pyproj", "geopandas", "fiona", "rasterio",
    "nltk", "spacy", "gensim", "textblob", "regex", "jieba",
    # ml / ai
    "tensorflow", "tensorboard", "keras", "torch", "torchvision", "torchaudio", "jax", "jaxlib", "transformers",
    "tokenizers", "huggingface-hub", "datasets", "safetensors", "accelerate", "sentencepiece", "xgboost", "lightgbm",
    "catboost", "onnx", "onnxruntime", "openai", "anthropic", "langchain", "langchain-core", "tiktoken", "mlflow",
    "wandb", "optuna", "ray", "triton", "einops", "timm",
    # web frameworks
    "django", "djangorestframework", "flask", "werkzeug", "jinja2", "markupsafe", "click", "fastapi", "starlette",
    "uvicorn", "gunicorn", "pydantic", "pydantic-core", "pydantic-settings", "sqlalchemy", "alembic", "psycopg2",
    "psycopg2-binary", "psycopg", "pymysql", "mysqlclient", "mysql-connector-python", "pymongo", "redis", "celery",
    "kombu", "billiard", "vine", "amqp", "flask-cors", "flask-sqlalchemy", "flask-login", "flask-wtf", "wtforms",
    "django-cors-headers", "django-environ", "channels", "graphene", "strawberry-graphql", "falcon", "bottle",
    "pyramid", "sanic", "aiofiles", "python-multipart", "email-validator", "mako", "chameleon", "streamlit", "gradio",
    "dash", "elasticsearch", "cassandra-driver", "sqlparse", "asyncpg", "aiomysql", "peewee", "pika", "kafka-python",
    "confluent-kafka", "paho-mqtt", "boltons",
    # testing / quality
    "pytest", "pytest-cov", "pytest-mock", "pytest-xdist", "pytest-asyncio", "pytest-timeout", "pluggy", "iniconfig",
    "coverage", "mock", "hypothesis", "nose", "faker", "factory-boy", "freezegun", "tox", "flake8", "pyflakes",
    "pycodestyle", "pylint", "astroid", "mypy", "mypy-extensions", "black", "isort", "ruff", "autopep8", "yapf",
    "bandit", "safety", "pre-commit", "identify", "cfgv", "nodeenv", "pyright", "selenium", "playwright",
    "beautifulsoup4", "soupsieve", "lxml", "html5lib", "scrapy", "parsel", "cssselect", "pyquery",
    # utils
    "six", "python-dateutil", "pytz", "tzdata", "tzlocal", "pyyaml", "attrs", "cattrs", "typing-extensions",
    "decorator", "wrapt", "simplejson", "ujson", "orjson", "jsonschema", "jsonschema-specifications", "referencing",
    "rpds-py", "jmespath", "more-itertools", "toolz", "cachetools", "colorama", "termcolor", "rich", "pygments",
    "prompt-toolkit", "wcwidth", "psutil", "docutils", "sphinx", "sphinx-rtd-theme", "markdown", "markdown-it-py",
    "mdurl", "babel", "python-dotenv", "loguru", "structlog", "sentry-sdk", "arrow", "pendulum", "humanize", "tenacity",
    "retrying", "backoff", "dill", "cloudpickle", "msgpack", "pexpect", "ptyprocess", "sh", "ipython", "ipykernel",
    "jupyter", "jupyterlab", "notebook", "nbformat", "nbconvert", "traitlets", "jupyter-core", "jupyter-client",
    "pyzmq", "tornado", "deprecated", "deprecation", "distro", "pywin32", "pyserial", "pyusb", "watchdog", "schedule",
    "apscheduler", "croniter", "isodate", "iso8601", "python-slugify", "unidecode", "emoji", "validators", "xmltodict",
    "defusedxml", "zeep", "suds", "requests-file", "pygithub", "gitpython", "gitdb", "smmap", "semver", "pyinstaller",
    "pyopengl", "pygame", "kivy", "pyqt5", "pyside6", "wxpython", "tk", "colorlog", "coloredlogs", "humanfriendly",
    "typer", "fire", "docopt", "argcomplete", "configparser", "future", "pathlib2", "contextlib2", "funcsigs",
    "enum34", "ipaddress", "futures", "singledispatch", "backports-zoneinfo", "exceptiongroup", "async-generator",
    "frozendict", "sortedcontainers", "bidict", "pytzdata", "python-json-logger", "jsonpointer", "jsonpatch",
    "marshmallow", "voluptuous", "cerberus", "pyjsparser", "boto", "jinja2-time", "cookiecutter", "pexpect",
)

# Real, established packages (not in POPULAR) whose names are close to an entry above; never reported.
KNOWN_REAL: frozenset[str] = frozenset({
    "ijson", "hjson", "json5", "demjson", "pyjson5", "pipx", "pyqt6", "pyside2", "cytoolz", "fakeredis", "plotnine", "trino", "zmq", "jinja", "psycopg-binary",
    "pytest-env", "types-requests", "types-pyyaml", "types-six", "nose2", "pyflake", "mock-open", "pyyaml-include",
    "httpie", "httpretty", "aiohttp-retry", "requests-cache", "requests-futures", "requests-ntlm", "requests-aws4auth",
    "django-filter", "django-redis", "flask-restful", "flask-migrate", "celery-redbeat", "black-macchiato",
    "isort-black", "numpydoc", "pandas-stubs", "scipy-stubs", "torchtext", "torchdata", "keras-nlp", "tensorflow-cpu",
    "tensorflow-gpu", "tensorflow-io", "redis-py-cluster", "aioredis", "pymssql", "pyodbc", "jsonpath", "jsonpath-ng",
    "python-jenkins", "python-gitlab", "python-ldap", "python-magic", "python-docx", "python-pptx", "pysaml2",
    "pyjks", "pyotp", "boto3-stubs", "botocore-stubs", "mypy-boto3", "ruamel-yaml", "yamllint", "yarg", "tqdm-joblib",
    "six-moves", "sixer", "dateparser", "datefinder", "tzwhere", "pytzwhere", "attr", "nox-poetry",
})

POPULAR: tuple[str, ...] = tuple(dict.fromkeys(_RAW))
