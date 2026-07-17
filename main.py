from fastapi import FastAPI, HTTPException, Request, UploadFile, File
import asyncio
import pytesseract
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any
from concurrent.futures import ThreadPoolExecutor
import io
from PIL import Image, ImageOps, UnidentifiedImageError


class ImageProcessor():
    def __init__(self, tesseract_path: str, tesseract_lang: str = 'eng+rus', max_workers: Optional[int] = None) -> None:
        """Задает параметры для tesseract и создает пул потоков"""
        self.tesseract_path = tesseract_path
        self.tesseract_lang = tesseract_lang
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

    def config_tesseract(self) -> None:
        """Устанавливает путь к tesseract и проверяет его работоспособность"""
        pytesseract.pytesseract.tesseract_cmd = self.tesseract_path
        try:
            pytesseract.get_tesseract_version()
        except Exception as e:
            raise RuntimeError(f'Tesseract is not available: {e}')


    def shutdown_executor(self) -> None:
        """Завершает работу пула перед остановкой приложения"""
        self.executor.shutdown(wait=True)


    def _process_one_image(self, file: Dict[str, Any]) -> Dict[str, str]:
        """
        Обрабатывает одно изображение

        Args:
            file (dict): содержит имя файла и массив байтов

        Returns:
           dict: содержит имя файла и текст/ошибку в зависимости от успешности обработки
        """
        try:
            image = Image.open(io.BytesIO(file['bytes']))
            gray_image = ImageOps.grayscale(image)
            # обработка через tesseract будет выполняться действительно параллельно,
            # тк это внешнее приложение => обработка вне интерпретатора => GIL отпускается
            text = pytesseract.image_to_string(gray_image, lang=self.tesseract_lang).strip()
            return {'filename': file['filename'], 'text': text}

        # отдельно отслеживается исключение, когда файл не является изображением, тк такая ошибка наиболее ожидаема
        except UnidentifiedImageError:
            return {'filename': file['filename'], 'error': 'File is not an image'}
        except Exception as e:
            return {'filename': file['filename'], 'error': str(e)}


    async def process(self, files: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, str]]]:
        """
        Обрабатывает набор изображений

        Args:
            files (list): список файлов для обработки, каждый файл представлен словарем
            с именем файла и массивом байтов

        Returns:
           dict: содержит списки 'processed' и 'unprocessed' для успешно и не успешно обработанных фалов,
           каждый файл представлен словарем с именем файла и текстом/ошибкой в зависимости от успешности обработки
        """

        # нельзя непосредственно запустить пул с map() внутри асинхронного кода, тк это заблокирует событийный цикл,
        # поэтому используется loop.run_in_executor, который добавляет задачу в пул и при этом возвращает awaitable-объект,
        # выполнение которого уже можно будет дождаться асинхронно
        loop = asyncio.get_running_loop()
        tasks = [loop.run_in_executor(self.executor, self._process_one_image, file) for file in files]
        results = await asyncio.gather(*tasks)

        processed = []
        unprocessed = []
        for result in results:
            if 'text' in result:
                processed.append(result)
            else:
                unprocessed.append(result)

        return {'processed': processed, 'unprocessed': unprocessed}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Управляет жизненным циклом приложения"""

    tesseract_path = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

    # создается один объект-обработчик, который будет использоваться для всех запросов
    image_processor = ImageProcessor(tesseract_path=tesseract_path, max_workers=4)
    image_processor.config_tesseract()
    app.state.image_processor = image_processor
    yield
    image_processor.shutdown_executor()


app = FastAPI(lifespan=lifespan)

@app.post("/process-images/")
async def process_images(request: Request, files: List[UploadFile] = File(...)) -> Dict[str, List[Dict[str, str]]]:
    """
    Обрабатывает запрос на распознавание набора изображений

    Args:
        files (list): список загруженных файлов

    Returns:
       dict: содержит списки 'processed' и 'unprocessed' для успешно и не успешно обработанных фалов,
        каждый файл представлен словарем с именем файла и текстом/ошибкой в зависимости от успешности обработки
    """
    if not files:
        raise HTTPException(status_code=400, detail='No file was uploaded')
    files_to_process = []
    unprocessed_files = []

    # асинхронно читаются файлы и отделяются те, которые прочитать не удалось
    for file in files:
        try:
            file_bytes = await file.read()
            files_to_process.append({'filename': file.filename, 'bytes': file_bytes})
        except Exception as e:
            unprocessed_files.append({'filename': file.filename, 'error': str(e)})

    # берется объект-обработчик, созданный при запуске
    processor = request.app.state.image_processor

    result = await processor.process(files_to_process)

    if result['unprocessed']:
        unprocessed_files.extend(result['unprocessed'])

    # если не удалось обработать ни одного файла, ответ возвращается со статусом ошибки клиента,
    # тк вероятнее всего проблема в отправленных файлах, а не в работе приложения (tesseract проверяется до)
    if not result['processed']:
        raise HTTPException(status_code=400, detail={'message': 'No file was successfully processed', 'unprocessed': unprocessed_files})

    # FastApi автоматически преобразует в JSON
    return {'processed': result['processed'], 'unprocessed': unprocessed_files}


@app.get("/")
async def root():
    return {"Work?": "Work"}



