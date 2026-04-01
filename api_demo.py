"""Multi-round API demo: voice/text command -> detect/grasp -> stop -> next command."""

from __future__ import annotations

from intent_api import IntentParser
from main_pipeline import GraspingAssistant
from speech_input import get_user_command_from_voice, get_last_speech_error


def main():
    parser = IntentParser(model="gpt-4o-mini")

    print("输入目标需求（例如：我想要矿泉水/蓝牙耳机/充电宝）。输入 q 退出。")
    print("每轮直接按回车=语音输入（优先本地ASR：faster-whisper；其次讯飞；最后OpenAI Whisper），或直接输入文字。")

    while True:
        raw = input("[回车语音 / 文字输入 / q退出] > ").strip()
        if raw.lower() in {"q", "quit", "exit", "退出"}:
            print("已退出。")
            break

        if raw == "":
            print("开始录音 4 秒，请说出您想要的物体...")
            user_text = get_user_command_from_voice(duration_sec=4.0, language="zh")
            if not user_text:
                detail = get_last_speech_error()
                print("语音识别失败（可改用文字输入重试）。")
                if detail:
                    print(f"失败原因: {detail}")
                continue
            print(f"语音识别结果: {user_text}")
        else:
            user_text = raw

        parsed = parser.parse_target(user_text=user_text, use_openai=True)
        if not parsed["ok"]:
            print("未识别出目标物体，请重试。")
            continue

        target = parsed["target"]
        print(f"识别目标: {target} (source={parsed['source']})")

        assistant = GraspingAssistant(config_path="config.yaml", enable_gpu=True)
        if not assistant.set_target_object(target):
            print(f"目标不受支持: {target}")
            continue

        print("开始摄像头实时引导，按 q 可手动退出本轮")
        session = assistant.run_camera_stream(camera_id=0, visualize=True)

        if session.get("acquired"):
            print("已检测到抓取成功，语音播报已停止。可以继续说下一个目标。")
        else:
            print(f"本轮结束：{session.get('reason', 'unknown')}。可以继续说下一个目标。")


if __name__ == "__main__":
    main()


