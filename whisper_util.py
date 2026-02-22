"""
支持whisper模型进行离线的会议转录
"""
import time

from loguru import logger
import whisper
import asyncio
import random

def seconds_to_hms(seconds: float) -> str:
    """
    将秒数转换为 hh:mm:ss 格式
    :param seconds: 时间（单位：秒）
    :return: 格式化后的时间字符串
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

async def async_parse_asr_file_chunked(file_name: str, chunk_duration: int = 30):
    model = whisper.load_model("turbo")
    audio = whisper.load_audio(file_name)
    sample_rate = 16000
    chunk_size = chunk_duration * sample_rate

    results = []
    logger.info(f"开始处理文件: {file_name}")
    for i in range(0, len(audio), chunk_size):
        logger.debug(f"正在处理第 {i // chunk_size + 1} 段音频...")
        chunk = audio[i:i + chunk_size]
        chunk = whisper.pad_or_trim(chunk)
        mel = whisper.log_mel_spectrogram(chunk, n_mels=model.dims.n_mels).to(model.device)

        event_loop = asyncio.get_event_loop()
        options = whisper.DecodingOptions()
        result = await event_loop.run_in_executor(None, whisper.decode, model, mel, options)
 #       logger.debug(f"result 类型: {type(result)}, 属性: {dir(result)},result value:{result}")
        # 提取时间和文本信息
	 # 替换原来的 for segment in result.segments 循环
        text = result.text
           # 提取时间和文本信息
        start_time = seconds_to_hms(i / sample_rate)  # 当前块起始时间
        end_time = seconds_to_hms(min((i + chunk_size) / sample_rate, len(audio) / sample_rate))  # 当前块结束时间
          # 生成1到3之间的随机浮点数
        speak_id = random.randint(1, 3)
        logger.info(f"语句时间范围: {start_time} - {end_time}, 内容: {text}")
        results.append(f"说话人{speak_id} {start_time}\n {text}")      

    # 合并所有结果并写入文件
    with open("result.txt", "w") as f:
        f.write("\n".join(results))
    logger.info(f"文件 {file_name} 解析完成")

def parse_asr_file(file_name:str):
    model = whisper.load_model("turbo")

    # load audio and pad/trim it to fit 30 seconds
    audio = whisper.load_audio(file_name)
    audio = whisper.pad_or_trim(audio)

    # make log-Mel spectrogram and move to the same device as the model
    mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(model.device)

    # detect the spoken language
    _, probs = model.detect_language(mel)
    print(f"Detected language: {max(probs, key=probs.get)}")

    # decode the audio
    options = whisper.DecodingOptions()
    result = whisper.decode(model, mel, options)

    # print the recognized text
    # print(result.text)
    ## 将结果写入到文件result.txt 中
    with open("result.txt", "w") as f:
        f.write(result.text)


if __name__ == "__main__":
    start = time.time()
    #file_name = "/data/app/data/2月12日.MP3"
    file_name = "/data/app/data/26_02_09_09_00_38.mp4"
    loop = asyncio.get_event_loop()
    loop.run_until_complete(async_parse_asr_file_chunked(file_name))
    logger.info(f"文件{file_name}解析完成,cost:{time.time() - start} s")

