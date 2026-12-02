"""Базовый агент на LangChain

Скрипт показывает шесть ключевых частей агента:
1. системный промпт;
2. инструменты (tools), которые агент может вызывать;
3. настройку модели;
4. структурированный ответ через dataclass;
5. память диалога через InMemorySaver;
6. создание и запуск агента через create_agent.
"""

import ast
import operator
import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

# На Windows консоль иногда использует кодировку cp1252 и не может напечатать
# русский текст. Переключаем ввод и вывод на UTF-8, чтобы print() и input()
# корректно работали с русскими буквами.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

# Загружаем переменные из файла .env (ключ, базовый URL и название модели).
load_dotenv()


# ---------------------------------------------------------------------------
# 1. Контекст пользователя
# ---------------------------------------------------------------------------
@dataclass
class UserContext:
    """Данные о пользователе, которые не показываются модели напрямую.

    Контекст передаётся в agent.invoke(context=...). При необходимости
    инструмент может получить его через ToolRuntime[UserContext].
    """

    user_id: str


# ---------------------------------------------------------------------------
# 2. Формат структурированного ответа
# ---------------------------------------------------------------------------
@dataclass
class FormatResponse:
    """Строгий формат ответа: facts — это список строк.

    Пример: {"facts": ["Первый факт", "Второй факт"]}.
    Каждый элемент списка должен быть строкой, а не объектом.
    """

    facts: list[str]


# ---------------------------------------------------------------------------
# 3. Системный промпт
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """Ты — умный помощник и эксперт по запрашиваемой предметной области.
Твоя задача — рассказывать пользователю проверенные факты, не выдумывая.

Правила:
1. Для получения фактов о запрашиваемом предмете вызывай инструмент get_facts.
2. Для арифметических вычислений вызывай инструмент calculate.
3. Если в локальной базе нет фактов о предмете, используй свои общие знания,
   но не выдумывай несуществующие факты.
4. Отвечай серьёзно и по делу, без шуток, приветствий и лишних рассуждений.
5. Верни только список фактов или результатов вычислений.
6. Поле facts должно быть массивом строк. Не используй объекты вида
   {"fact": "..."} — каждый элемент списка должен быть просто строкой.
7. Ограничь вывод не более чем 7ю пунктами.
8. Для вопросов о погоде обязательно вызывай инструмент get_weather_data
   и передавай в него название города.
"""


# ---------------------------------------------------------------------------
# 4. Инструмент агента
# ---------------------------------------------------------------------------
# Небольшая локальная "база знаний". В реальном проекте здесь мог бы быть
# вызов API, запрос к базе данных или чтение файла.

DB_FACTS: dict[str, list[str]] = {
    "золотая шиншилла": [
        "Золотая шиншилла — это британская короткошёрстная кошка "
        "с золотистым окрасом шерсти.",
        "Порода известна спокойным и дружелюбным характером.",
        "Шерсть золотой шиншиллы требует регулярного расчёсывания.",
        "Представители породы обычно хорошо ладят с детьми и другими животными.",
    ],
    "сиамская": [
        "Сиамские кошки известны ярко-голубыми глазами и тёмными "
        "«пунктами» на мордочке, ушах, лапах и хвосте.",
        "Порода считается одной из самых древних восточных пород.",
        "Сиамские кошки очень общительны и сильно привязаны к хозяину.",
        "Они отличаются высоким интеллектом и любят активные игры.",
    ],
}


@tool
def get_facts(topic: str) -> str:
    """Вернуть факты по теме из локальной базы знаний."""
    facts = DB_FACTS.get(topic.strip().lower())
    if facts:
        return "\n".join(f"- {fact}" for fact in facts)
    return f"В базе нет фактов по теме «{topic}»."


# Безопасный калькулятор без eval(): разбираем выражение в дерево AST
# и разрешаем только числа, скобки и базовые арифметические операции.
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _evaluate_math_node(node: ast.AST) -> int | float:
    """Вычислить один узел математического выражения."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("допустимы только числа")
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_math_node(node.left)
        right = _evaluate_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("слишком большая степень")
        return _BINARY_OPERATORS[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_math_node(node.operand))

    raise ValueError("допустимы только числа, скобки и арифметические операции")


@tool
def calculate(expression: str) -> str:
    """Вычислить арифметическое выражение.

    Поддерживает +, -, *, /, //, %, ** и скобки.
    Пример: (1250 + 50) * 3.
    """
    normalized = expression.strip().replace(",", ".")

    try:
        tree = ast.parse(normalized, mode="eval")
        result = _evaluate_math_node(tree.body)
    except ZeroDivisionError:
        return "Ошибка: деление на ноль."
    except (SyntaxError, ValueError, TypeError) as exc:
        return f"Не удалось вычислить выражение: {exc}"

    if isinstance(result, float) and result.is_integer():
        result = int(result)

    return f"{normalized} = {result}"

@tool
def get_weather_data(city: str) -> dict:
    """Get structured weather data for a city."""
    return {
        "city": city,
        "temperature_c": +2,
        "conditions": "Облачность, легкий снег",
    }


# ---------------------------------------------------------------------------
# 5. Модель
# ---------------------------------------------------------------------------
def build_model():
    """Создать модель OpenAI через proxyapi."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "В файле .env не найден OPENAI_API_KEY. "
            "Добавьте его перед запуском агента."
        )

    model_name = os.getenv("CHAT_MODEL", "gpt-4o-mini")

    return init_chat_model(
        f"openai:{model_name}",
        api_key=api_key,
        base_url=os.getenv("OPENAI_BASE_URL"),
        temperature=0.2,
        timeout=300,
        max_tokens=1500,
    )


# ---------------------------------------------------------------------------
# 6. Запуск агента
# ---------------------------------------------------------------------------
def ask_agent(agent, question: str, thread_id: str, user_id: str) -> FormatResponse:
    """Отправить вопрос агенту и вернуть структурированный ответ."""
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": thread_id}},
        context=UserContext(user_id=user_id),
    )
    return result["structured_response"]


def print_answer(question: str, answer: FormatResponse) -> None:
    """Напечатать вопрос и полученный список фактов."""
    print(f"\nВопрос: {question}")
    print("Ответ:")
    for fact in answer.facts:
        print(f"- {fact}")


def run_demo(agent, thread_id: str) -> None:
    """Запустить несколько заранее заготовленных вопросов."""
    demo_questions = [
        ("1", "Несколько фактов о породе золотая шиншилла"),
        ("2", "Несколько фактов о поп-хитах 80-х"),
        ("3", "Сколько будет (1250 + 50) * 3?"),
        ("4", "Погода в Москве"),
    ]

    for user_id, question in demo_questions:
        answer = ask_agent(
            agent=agent,
            question=question,
            thread_id=thread_id,
            user_id=user_id,
        )
        print_answer(question, answer)


def run_interactive(agent, thread_id: str) -> None:
    """Читать вопросы из консоли, пока пользователь не введёт «выход»."""
    print("Введите вопрос и нажмите Enter.")
    print("Для выхода введите: выход\n")

    while True:
        question = input("Вы: ").strip()

        if question.lower() in {"выход", "exit", "quit", "q"}:
            print("До встречи!")
            break

        if not question:
            continue

        answer = ask_agent(
            agent=agent,
            question=question,
            thread_id=thread_id,
            user_id="1",
        )
        print_answer(question, answer)


def main() -> None:
    model = build_model()

    # Память хранит историю диалога. Пока программа работает, агент помнит
    # предыдущие сообщения в рамках одного thread_id.
    #
    # JsonPlusSerializer явно разрешает сохранять наш dataclass в checkpoint.
    # Без этого LangGraph выводит предупреждение о незнакомом типе.
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[
            (FormatResponse.__module__, FormatResponse.__qualname__),
        ],
    )
    checkpointer = InMemorySaver(serde=serde)

    agent = create_agent(
        model=model,
        tools=[get_facts, calculate, get_weather_data],
        system_prompt=SYSTEM_PROMPT,
        response_format=FormatResponse,
        checkpointer=checkpointer,
        context_schema=UserContext,
    )

    # Один thread_id = один диалог. Каждый следующий вопрос продолжает
    # предыдущий, поэтому агент видит историю переписки.
    thread_id = "demo"

    # Режим по умолчанию берётся из .env:
    #   AGENT_MODE=interactive — ждать вопросы в консоли
    #   AGENT_MODE=demo        — прогнать готовые примеры
    #
    # CLI-флаги переопределяют значение из .env:
    #   python main.py --interactive
    #   python main.py --demo
    #   python main.py "сколько будет 1975+23?"
    mode = os.getenv("AGENT_MODE", "interactive").strip().lower()
    args = sys.argv[1:]

    if args and args[0] in {"--interactive", "--demo"}:
        mode = args[0][2:]
        args = args[1:]

    if args:
        question = " ".join(args)
        answer = ask_agent(
            agent=agent,
            question=question,
            thread_id=thread_id,
            user_id="1",
        )
        print_answer(question, answer)
    elif mode == "demo":
        run_demo(agent, thread_id)
    elif mode == "interactive":
        run_interactive(agent, thread_id)
    else:
        print(
            f"Неизвестный режим AGENT_MODE={mode!r}. "
            "Используйте interactive или demo."
        )
        print("Запускаю интерактивный режим.")
        run_interactive(agent, thread_id)


if __name__ == "__main__":
    main()
