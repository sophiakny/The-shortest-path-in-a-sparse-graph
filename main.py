"""Інтерфейс командного рядка для пошуку найкоротших шляхів і бенчмарків."""

import argparse
import math
import os
import subprocess
import sys
import time
import matplotlib.pyplot as plt

from src.bellman_ford import bellman_ford
from src.bmssp import sssp
from src.dijkstra import dijkstra
from src.graph_utils import load_graph, reconstruct_path
from src.benchmark import benchmark

GREEN_BOLD = "\033[1;32m"
CYAN_BOLD = "\033[1;36m"
GRAY = "\033[90m"
RESET_STYLE = "\033[0m"

BENCHMARK_DEFAULTS = {
    "size": ([1000, 10000, 100000, 500000, 1000000], "Кількість вершин (m/n = 2)"),
    "sparsity": ([1, 2, 4, 16, 64], "Ребер на вершину m/n (n = 10 000)"),
}

TEXT = {
    "ua": {
        "prog_desc": "Пошук найкоротшого шляху в орієнтованому розрідженому графі.",
        "epilog": (
            "Приклади:\n"
            "  python main.py path data/graphs/graph.csv 1 50\n"
            "  python main.py show data/graphs/graph.csv 1 50 --algo all\n"
            "  python main.py --lang eng show data/graphs/graph.csv 1 50\n"
            "  python main.py benchmark --group size --sizes 1000 10000\n\n"
            "Для прапорців конкретної команди: python main.py <команда> --help"
        ),
        "lang_help": "Мова інтерфейсу та довідки (ua або eng).",
        "help_flag": "Показати цю довідку та вийти.",
        "cmd_help": "Доступні команди",
        "path_help": "Вивести точний список ребер-кортежів і довжину шляху без кольорів.",
        "show_help": "Показати форматований маршрут (a -> b -> c) з підсвіткою та часом.",
        "bench_help": "Запустити порівняльний бенчмарк трьох алгоритмів.",
        "csv_help": "Шлях до CSV-файлу з графом (source, target, weight).",
        "src_help": "Назва початкової вершини.",
        "dst_help": "Назва цільової вершини.",
        "algo_help": "Алгоритм пошуку (за замовчуванням: bmssp).",
        "no_cd_help": "Вимкнути перетворення до сталого степеня у BMSSP.",
        "no_color_help": "Вимкнути ANSI-кольори у виводі show.",
        "group_help": (
            "Тест бенчмарку: 'size' змінює кількість вершин (по 2 ребра на вершину), "
            "'sparsity' змінює кількість ребер на одну вершину (у графі 10 000 вершин), "
            "'both' запускає обидва тести й будує два графіки поруч."
        ),
        "sizes_help": (
            "Які саме тестові графи запустити: для 'size' — кількість вершин із "
            "[1000, 10000, 100000, 500000, 1000000]; "
            "для 'sparsity' — кількість ребер на одну вершину із [1, 2, 4, 16, 64]."
        ),
        "err_same_node": "Помилка: початкова і цільова вершини мають бути різними.",
        "err_file": "Помилка: файл '{path}' не знайдено.",
        "err_empty": "Помилка: граф у файлі '{path}' порожній.",
        "err_csv": "Помилка читання CSV '{path}': {err}",
        "err_node": "Помилка: вершину '{node}' не знайдено у графі.",
        "sample_nodes": "Приклади вершин у файлі: {items}",
        "err_neg_algo": (
            "Помилка: граф містить від'ємні ваги. "
            "Алгоритм '{algo}' їх не підтримує; використайте --algo bellman-ford."
        ),
        "err_neg_cycle": "Помилка: від початкової вершини досяжний від'ємний цикл.",
        "skipped_neg": "пропущено (граф має від'ємні ваги)",
        "label_graph": "Граф",
        "label_vertices": "вершин",
        "label_edges_count": "ребер",
        "label_route": "Маршрут",
        "label_distance": "Довжина",
        "label_hops": "Кількість ребер",
        "label_time": "Час",
        "unreachable": "Шляху не існує (вершина недосяжна).",
        "sizes_need_group": "Помилка: --sizes потребує --group size або --group sparsity.",
        "menu_title": (
            "\nМеню:\n"
            "  1. Знайти найкоротший шлях (форматований вивід)\n"
            "  2. Знайти найкоротший шлях (точний вивід)\n"
            "  3. Запустити бенчмарк\n"
            "  4. Показати довідку CLI\n"
            "  5. Змінити мову (ua / eng)\n"
            "  quit - Вихід"
        ),
        "prompt_choice": "Оберіть пункт: ",
        "prompt_csv": "Шлях до CSV [data/graphs/graph.csv]: ",
        "prompt_src": "Початкова вершина: ",
        "prompt_dst": "Цільова вершина: ",
        "prompt_algo": "Алгоритм (dijkstra, bellman-ford, bmssp, all) [bmssp]: ",
        "bench_series_info": (
            "Доступні тести швидкодії:\n"
            "  size     - збільшення кількості вершин, по 2 ребра на кожну вершину\n"
            "             (доступно: 1000, 10000, 100000, 500000, 1000000 вершин)\n"
            "  sparsity - збільшення кількості ребер на одну вершину при 10 000 вершин\n"
            "             (доступно: 1, 2, 4, 16, 64 ребер на вершину)\n"
            "  both     - запустити обидва тести з усіма стандартними графами"
        ),
        "prompt_group": "Оберіть тест (size, sparsity, both) [both]: ",
        "prompt_sizes_size": (
            "Скільки вершин тестувати "
            "(через пробіл із 1000, 10000, 100000, 500000, 1000000; Enter = усі): "
        ),
        "prompt_sizes_sparsity": (
            "Скільки ребер на одну вершину тестувати "
            "(через пробіл із 1, 2, 4, 16, 64; Enter = усі): "
        ),
        "prompt_continue": "\nНатисніть Enter, щоб продовжити...",
        "err_menu_choice": "Помилка: введіть цифру від 1 до 5 або 'quit'.",
        "err_algo_choice": "Помилка: невідомий алгоритм '{algo}'.",
        "err_group_choice": "Помилка: оберіть size, sparsity або both.",
        "err_sizes_int": "Помилка: значення мають бути цілими числами.",
        "err_sizes_invalid": "Помилка: оберіть лише значення з доступного списку {allowed}.",
        "err_empty_vertex": "Помилка: назви вершин не можуть бути порожніми.",
    },
    "eng": {
        "prog_desc": "Shortest-path finder for directed sparse graphs.",
        "epilog": (
            "Examples:\n"
            "  python main.py path data/graphs/graph.csv 1 50\n"
            "  python main.py show data/graphs/graph.csv 1 50 --algo all\n"
            "  python main.py --lang eng show data/graphs/graph.csv 1 50\n"
            "  python main.py benchmark --group size --sizes 1000 10000\n\n"
            "For command-specific flags: python main.py <command> --help"
        ),
        "lang_help": "CLI and help language (ua or eng).",
        "help_flag": "Show this help message and exit.",
        "cmd_help": "Available commands",
        "path_help": "Print the exact edge-tuple list and path length without colors.",
        "show_help": "Display a formatted route (a -> b -> c) with highlights and timing.",
        "bench_help": "Run the comparative benchmark across all three algorithms.",
        "csv_help": "Path to a CSV graph file (source, target, weight).",
        "src_help": "Source vertex name.",
        "dst_help": "Destination vertex name.",
        "algo_help": "Shortest-path algorithm (default: bmssp).",
        "no_cd_help": "Disable constant-degree graph conversion in BMSSP.",
        "no_color_help": "Disable ANSI colors in show output.",
        "group_help": (
            "Benchmark test: 'size' scales the number of vertices (2 edges per vertex), "
            "'sparsity' scales how many edges leave each vertex (always 10,000 vertices), "
            "'both' runs both tests and shows two charts side by side."
        ),
        "sizes_help": (
            "Which test graphs to run: for 'size', vertex counts from "
            "[1000, 10000, 100000, 500000, 1000000]; "
            "for 'sparsity', edges per vertex from [1, 2, 4, 16, 64]."
        ),
        "err_same_node": "Error: source and destination vertices must be different.",
        "err_file": "Error: file '{path}' not found.",
        "err_empty": "Error: graph in '{path}' is empty.",
        "err_csv": "Error reading CSV '{path}': {err}",
        "err_node": "Error: vertex '{node}' was not found in the graph.",
        "sample_nodes": "Sample vertices in file: {items}",
        "err_neg_algo": (
            "Error: graph contains negative weights. "
            "Algorithm '{algo}' does not support them; use --algo bellman-ford."
        ),
        "err_neg_cycle": "Error: negative cycle reachable from the source vertex.",
        "skipped_neg": "skipped (graph has negative weights)",
        "label_graph": "Graph",
        "label_vertices": "vertices",
        "label_edges_count": "edges",
        "label_route": "Route",
        "label_distance": "Distance",
        "label_hops": "Edge count",
        "label_time": "Time",
        "unreachable": "No path exists (destination is unreachable).",
        "sizes_need_group": "Error: --sizes requires --group size or --group sparsity.",
        "menu_title": (
            "\nMenu:\n"
            "  1. Find shortest path (formatted output)\n"
            "  2. Find shortest path (exact output)\n"
            "  3. Run benchmark\n"
            "  4. Show CLI help\n"
            "  5. Switch language (ua / eng)\n"
            "  quit - Exit"
        ),
        "prompt_choice": "Select option: ",
        "prompt_csv": "CSV file path [data/graphs/graph.csv]: ",
        "prompt_src": "Source vertex: ",
        "prompt_dst": "Destination vertex: ",
        "prompt_algo": "Algorithm (dijkstra, bellman-ford, bmssp, all) [bmssp]: ",
        "bench_series_info": (
            "Available speed tests:\n"
            "  size     - increase the number of vertices, keeping 2 edges per vertex\n"
            "             (available: 1000, 10000, 100000, 500000, 1000000 vertices)\n"
            "  sparsity - increase edges per vertex on a 10,000-vertex graph\n"
            "             (available: 1, 2, 4, 16, 64 edges per vertex)\n"
            "  both     - run both tests with all default graphs"
        ),
        "prompt_group": "Choose test (size, sparsity, both) [both]: ",
        "prompt_sizes_size": (
            "Vertex counts to test "
            "(space-separated from 1000, 10000, 100000, 500000, 1000000; Enter = all): "
        ),
        "prompt_sizes_sparsity": (
            "Edges per vertex to test "
            "(space-separated from 1, 2, 4, 16, 64; Enter = all): "
        ),
        "prompt_continue": "\nPress Enter to continue...",
        "err_menu_choice": "Error: enter a number from 1 to 5 or 'quit'.",
        "err_algo_choice": "Error: unknown algorithm '{algo}'.",
        "err_group_choice": "Error: choose size, sparsity, or both.",
        "err_sizes_int": "Error: values must be integers.",
        "err_sizes_invalid": "Error: choose only values from {allowed}.",
        "err_empty_vertex": "Error: vertex names cannot be empty.",
    },
}


def main() -> int:
    """Точка входу CLI."""
    # Pre-parse --lang without triggering --help so help text uses the chosen language.
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--lang", choices=["ua", "eng"], default="ua")
    known, remaining = pre_parser.parse_known_args(sys.argv[1:])

    if not remaining:
        return run_interactive_menu(known.lang)

    parser, _ = build_parser(known.lang)
    args = parser.parse_args(sys.argv[1:])
    messages = TEXT[args.lang]

    if args.command == "benchmark":
        return handle_benchmark_command(args, messages)
    return handle_path_command(args, messages, pretty=args.command == "show")


def run_interactive_menu(lang: str) -> int:
    """Запускає інтерактивне меню з покроковим введенням параметрів."""
    while True:
        clear_screen()
        messages = TEXT[lang]
        print(messages["menu_title"])

        choice = input(messages["prompt_choice"]).strip().lower()
        while choice not in ("1", "2", "3", "4", "5", "quit"):
            print(messages["err_menu_choice"])
            choice = input(messages["prompt_choice"]).strip().lower()

        if choice == "quit":
            return 0
        if choice == "5":
            lang = "eng" if lang == "ua" else "ua"
            continue

        clear_screen()

        if choice == "1":
            prompt_and_run_path(messages, pretty=True)
        elif choice == "2":
            prompt_and_run_path(messages, pretty=False)
        elif choice == "3":
            prompt_and_run_benchmark(messages)
        else:
            parser, command_parsers = build_parser(lang)
            parser.print_help()
            for subparser in command_parsers:
                print("\n" + "-" * 60)
                subparser.print_help()

        input(messages["prompt_continue"])


def prompt_and_run_path(messages: dict[str, str], pretty: bool) -> None:
    """Запитує параметри маршруту в користувача та запускає пошук шляху."""

    csv_path = input(messages["prompt_csv"]).strip() or "data/graphs/graph.csv"

    source = input(messages["prompt_src"]).strip()
    while not source:
        print(messages["err_empty_vertex"])
        source = input(messages["prompt_src"]).strip()

    destination = input(messages["prompt_dst"]).strip()
    while not destination:
        print(messages["err_empty_vertex"])
        destination = input(messages["prompt_dst"]).strip()

    algo = input(messages["prompt_algo"]).strip() or "bmssp"
    while algo not in ("dijkstra", "bellman-ford", "bmssp", "all"):
        print(messages["err_algo_choice"].format(algo=algo))
        algo = input(messages["prompt_algo"]).strip() or "bmssp"

    args = argparse.Namespace(
        csv_path=csv_path,
        source=source,
        destination=destination,
        algo=algo,
        no_constant_degree=False,
        no_color=False,
    )
    handle_path_command(args, messages, pretty=pretty)


def prompt_and_run_benchmark(messages: dict[str, str]) -> None:
    """Запитує параметри бенчмарку в користувача та запускає його."""
    print(messages["bench_series_info"])
    group = input(messages["prompt_group"]).strip() or "both"
    while group not in ("size", "sparsity", "both"):
        print(messages["err_group_choice"])
        group = input(messages["prompt_group"]).strip() or "both"

    sizes = None
    if group != "both":
        allowed = BENCHMARK_DEFAULTS[group][0]
        prompt_key = "prompt_sizes_size" if group == "size" else "prompt_sizes_sparsity"
        while True:
            sizes_input = input(messages[prompt_key]).strip()
            if not sizes_input:
                break
            try:
                parsed = [int(item) for item in sizes_input.split()]
            except ValueError:
                print(messages["err_sizes_int"])
                continue
            if any(value not in allowed for value in parsed):
                print(messages["err_sizes_invalid"].format(allowed=allowed))
                continue
            sizes = parsed
            break

    args = argparse.Namespace(group=group, sizes=sizes)
    handle_benchmark_command(args, messages)


def handle_path_command(
    args: argparse.Namespace,
    messages: dict[str, str],
    pretty: bool,
) -> int:
    """Виконує команди path та show."""
    if pretty and args.source == args.destination:
        print(messages["err_same_node"])
        return 1

    try:
        adj, name_to_id, id_to_name, has_negative = load_graph(args.csv_path)
    except FileNotFoundError:
        print(messages["err_file"].format(path=args.csv_path))
        return 1
    except ValueError as err:
        print(messages["err_csv"].format(path=args.csv_path, err=err))
        return 1

    if not adj:
        print(messages["err_empty"].format(path=args.csv_path))
        return 1

    source_id = resolve_vertex(args.source, name_to_id, id_to_name, messages)
    if source_id is None:
        return 1
    destination_id = resolve_vertex(args.destination, name_to_id, id_to_name, messages)
    if destination_id is None:
        return 1

    requested = ["dijkstra", "bellman-ford", "bmssp"] if args.algo == "all" else [args.algo]
    if has_negative and len(requested) == 1 and requested[0] != "bellman-ford":
        print(messages["err_neg_algo"].format(algo=requested[0]))
        return 1

    skipped = [name for name in requested if has_negative and name != "bellman-ford"]
    active = [name for name in requested if name not in skipped]
    constant_degree = not args.no_constant_degree

    results = []
    for name in active:
        start_time = time.perf_counter()
        try:
            if name == "dijkstra":
                raw_result = dijkstra(adj, source_id)
            elif name == "bellman-ford":
                raw_result = bellman_ford(adj, source_id)
            else:
                raw_result = sssp(adj, source_id, constant_degree=constant_degree)
        except ValueError:
            print(messages["err_neg_cycle"])
            return 1
        elapsed = time.perf_counter() - start_time

        edges, distance = reconstruct_path(raw_result, source_id, destination_id)
        named_edges = [(id_to_name[u], id_to_name[v]) for u, v in edges]
        results.append((name, named_edges, distance, elapsed))

    if not pretty:
        print_plain_results(results, skipped, messages)
        return 0

    print_pretty_results(args, adj, results, skipped, messages)
    return 0


def print_plain_results(
    results: list[tuple[str, list[tuple[str, str]], float, float]],
    skipped: list[str],
    messages: dict[str, str],
) -> None:
    """Друкує точний вивід для команди path без кольорів."""
    if len(results) == 1 and not skipped:
        _, named_edges, distance, _ = results[0]
        print(f"{messages['label_route']}: {named_edges}")
        print(f"{messages['label_distance']}: {distance}")
        return

    for name, named_edges, distance, _ in results:
        print(
            f"{name}: {messages['label_distance']} = {distance} | "
            f"{messages['label_route']}: {named_edges}"
        )
    for name in skipped:
        print(f"{name}: {messages['skipped_neg']}")


def print_pretty_results(
    args: argparse.Namespace,
    adj: list[list[tuple[int, float]]],
    results: list[tuple[str, list[tuple[str, str]], float, float]],
    skipped: list[str],
    messages: dict[str, str],
) -> None:
    """Друкує форматований вивід маршруту та часу для команди show."""
    colored = not args.no_color
    edge_count = sum(len(outgoing_edges) for outgoing_edges in adj)
    divider = f"{GRAY}{'-' * 60}{RESET_STYLE}" if colored else "-" * 60

    print(divider)
    print(
        f"{messages['label_graph']}: {args.csv_path} "
        f"({len(adj)} {messages['label_vertices']}, {edge_count} {messages['label_edges_count']})"
    )
    print(divider)

    _, named_edges, distance, _ = results[0]
    if math.isinf(distance):
        print(messages["unreachable"])
    else:
        nodes = [named_edges[0][0]]
        nodes.extend((dest for _, dest in named_edges))

        if colored:
            styled_nodes = [f"{GREEN_BOLD}{nodes[0]}{RESET_STYLE}"]
            styled_nodes.extend(nodes[1:-1])
            styled_nodes.append(f"{CYAN_BOLD}{nodes[-1]}{RESET_STYLE}")

            route = f" {GRAY}->{RESET_STYLE} ".join(styled_nodes)
        else:
            route = " -> ".join(nodes)
        print(f"{messages['label_route']}: {route}")

    print(f"{messages['label_distance']}: {distance}")
    print(f"{messages['label_hops']}: {len(named_edges)}")
    print(divider)

    for name, _, algo_distance, elapsed in results:
        dist_text = (
            "inf"
            if math.isinf(algo_distance)
            else f"{algo_distance:.4f}".rstrip("0").rstrip(".")
        )
        print(
            f"{name:<13} {messages['label_distance']}={dist_text:<10}  "
            f"{messages['label_time']}={elapsed * 1000:.2f} ms"
        )
    for name in skipped:
        print(f"{name:<13} {messages['skipped_neg']}")
    print(divider)


def handle_benchmark_command(args: argparse.Namespace, messages: dict[str, str]) -> int:
    """Запускає бенчмарк із src/benchmark.py."""
    if args.sizes and args.group == "both":
        print(messages["sizes_need_group"])
        return 1

    if args.group == "both":
        size_defaults, size_xlabel = BENCHMARK_DEFAULTS["size"]
        sparsity_defaults, sparsity_xlabel = BENCHMARK_DEFAULTS["sparsity"]

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        benchmark("size", size_defaults)
        plt.xlabel(size_xlabel)

        plt.subplot(1, 2, 2)
        benchmark("sparsity", sparsity_defaults)
        plt.xlabel(sparsity_xlabel)
    else:
        default_sizes, xlabel = BENCHMARK_DEFAULTS[args.group]
        if args.sizes and any(value not in default_sizes for value in args.sizes):
            print(messages["err_sizes_invalid"].format(allowed=default_sizes))
            return 1
        benchmark(args.group, args.sizes or default_sizes)
        plt.xlabel(xlabel)

    plt.tight_layout()
    plt.show()
    return 0


def build_parser(lang: str) -> tuple[argparse.ArgumentParser, list[argparse.ArgumentParser]]:
    """Створює парсер argparse із текстами обраною мовою."""
    messages = TEXT[lang]
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=messages["prog_desc"],
        epilog=messages["epilog"],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
    )
    parser.add_argument("-h", "--help", action="help", help=messages["help_flag"])
    parser.add_argument(
        "--lang",
        choices=["ua", "eng"],
        default=lang,
        help=messages["lang_help"],
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        title=messages["cmd_help"],
    )

    path_parser = subparsers.add_parser(
        "path",
        help=messages["path_help"],
        description=messages["path_help"],
        add_help=False,
    )
    add_common_path_args(path_parser, messages)

    show_parser = subparsers.add_parser(
        "show",
        help=messages["show_help"],
        description=messages["show_help"],
        add_help=False,
    )
    add_common_path_args(show_parser, messages)
    show_parser.add_argument("--no-color", action="store_true", help=messages["no_color_help"])

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help=messages["bench_help"],
        description=messages["bench_help"],
        add_help=False,
    )
    benchmark_parser.add_argument("-h", "--help", action="help", help=messages["help_flag"])
    benchmark_parser.add_argument(
        "--group",
        choices=["size", "sparsity", "both"],
        default="both",
        help=messages["group_help"],
    )
    benchmark_parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        help=messages["sizes_help"],
    )
    benchmark_parser.add_argument(
        "--lang",
        choices=["ua", "eng"],
        default=argparse.SUPPRESS,
        help=messages["lang_help"],
    )

    return parser, [path_parser, show_parser, benchmark_parser]


def add_common_path_args(
    subparser: argparse.ArgumentParser,
    messages: dict[str, str],
) -> None:
    """Додає спільні аргументи для команд path і show."""
    subparser.add_argument("-h", "--help", action="help", help=messages["help_flag"])
    subparser.add_argument("csv_path", help=messages["csv_help"])
    subparser.add_argument("source", help=messages["src_help"])
    subparser.add_argument("destination", help=messages["dst_help"])
    subparser.add_argument(
        "-a",
        "--algo",
        choices=["dijkstra", "bellman-ford", "bmssp", "all"],
        default="bmssp",
        help=messages["algo_help"],
    )
    subparser.add_argument(
        "--no-constant-degree",
        action="store_true",
        help=messages["no_cd_help"],
    )
    subparser.add_argument(
        "--lang",
        choices=["ua", "eng"],
        default=argparse.SUPPRESS,
        help=messages["lang_help"],
    )


def resolve_vertex(
    node: str,
    name_to_id: dict[str, int],
    id_to_name: list[str],
    messages: dict[str, str],
) -> int | None:
    """Повертає індекс вершини або None після виводу повідомлення про помилку."""
    if node in name_to_id:
        return name_to_id[node]

    print(messages["err_node"].format(node=node))
    sample = ", ".join(id_to_name[:3])
    print(messages["sample_nodes"].format(items=sample))
    return None


def clear_screen() -> None:
    """Очищає екран термінала."""
    subprocess.run("cls" if os.name == "nt" else "clear", shell=True, check=False)


if __name__ == "__main__":
    raise SystemExit(main())
