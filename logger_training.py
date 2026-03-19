import logging
import os
from datetime import datetime
import sys

def setup_logger(name="titanic_ml"):
    # Cria pasta de logs se não existir
    if not os.path.exists("logs"):
        os.makedirs("logs")

    # Nome do arquivo com data e hora
    log_filename = datetime.now().strftime(f"logs/{name}_%Y-%m-%d_%H-%M-%S.log")

    # Configura o logger raiz do Python
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # Se o logger raiz já tiver handlers, remove-os (evita duplicação)
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Formato da mensagem
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    # Handler para arquivo (sem rotação, pois queremos novo arquivo por execução)
    file_handler = logging.FileHandler(log_filename, encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Handler para console
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger