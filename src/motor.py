import argparse
import csv
import json
import os
import re
import sys
import time
from enum import Enum
from pathlib import Path

import groq
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

MODELO = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
RUTA_PROMPT = Path(__file__).resolve().parent / "prompts" / "clasificar_consulta.txt"
MAX_REINTENTOS = 1


# ---------------------------------------------------------------- Contrato
class Categoria(str, Enum):
    ESTADO_PEDIDO = "estado_pedido"
    CAMBIO = "cambio"
    DEVOLUCION = "devolucion"
    OTRA = "otra"


class Entrada(BaseModel):
    consulta: str = Field(min_length=5, max_length=1000)
    id_pedido: str | None = Field(default=None, pattern=r"^TS-\d{6}$")


class Salida(BaseModel):
    categoria: Categoria
    respuesta_sugerida: str = Field(min_length=10, max_length=600)
    requiere_humano: bool
    confianza: float = Field(ge=0.0, le=1.0)


class ErrorCampo(BaseModel):
    campo: str
    mensaje: str
    tipo: str


class Metricas(BaseModel):
    input_tokens: int
    output_tokens: int
    costo_usd: float | None = None
    latencia_ms: float
    intentos: int


class Resultado(BaseModel):
    ok: bool
    salida: Salida | None = None
    error: dict | None = None
    metricas: Metricas | None = None


# ---------------------------------------------------------------- Utilidades
def errores_de_validacion(e: ValidationError) -> list[ErrorCampo]:
    salida = []
    for err in e.errors():
        campo = ".".join(str(x) for x in err["loc"]) or "(raiz)"
        salida.append(ErrorCampo(campo=campo, mensaje=err["msg"], tipo=err["type"]))
    return salida


def extraer_json(texto: str) -> dict:
    limpio = texto.strip()
    # Quita etiquetas <think>...</think> si se usa un modelo con razonamiento (ej. Qwen)
    limpio = re.sub(r"<think>.*?</think>", "", limpio, flags=re.DOTALL).strip()
    # Quita bloques ```json ... ``` si el modelo los agrega
    bloque = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", limpio, flags=re.DOTALL)
    if bloque:
        limpio = bloque.group(1)
    return json.loads(limpio)


def costo_usd(input_tokens: int, output_tokens: int) -> float | None:
    p_in = os.getenv("PRECIO_INPUT_USD_POR_MTOK", "").strip()
    p_out = os.getenv("PRECIO_OUTPUT_USD_POR_MTOK", "").strip()
    if not p_in or not p_out:
        return None
    return round((input_tokens * float(p_in) + output_tokens * float(p_out)) / 1_000_000, 6)


_cliente: groq.Groq | None = None


def cliente() -> groq.Groq:
    global _cliente
    if _cliente is None:
        _cliente = groq.Groq()  # lee GROQ_API_KEY del entorno
    return _cliente


def llamar_modelo(system: str, mensajes: list[dict]) -> tuple[str, dict]:
    t0 = time.perf_counter()
    mensajes_completos = [{"role": "system", "content": system}] + mensajes
    resp = cliente().chat.completions.create(
        model=os.getenv("GROQ_MODEL", MODELO),
        max_tokens=600,
        temperature=0,
        messages=mensajes_completos,
    )
    latencia = (time.perf_counter() - t0) * 1000
    texto = resp.choices[0].message.content or ""
    uso = {
        "input_tokens": resp.usage.prompt_tokens if resp.usage else 0,
        "output_tokens": resp.usage.completion_tokens if resp.usage else 0,
        "latencia_ms": latencia,
    }
    return texto, uso


# ---------------------------------------------------------------- Motor
def procesar(consulta: str, id_pedido: str | None = None) -> Resultado:
    # 1) Validar la entrada antes de gastar tokens
    try:
        entrada = Entrada(consulta=consulta, id_pedido=id_pedido)
    except ValidationError as e:
        return Resultado(
            ok=False,
            error={
                "codigo": "ENTRADA_INVALIDA",
                "errores": [x.model_dump() for x in errores_de_validacion(e)],
            },
        )

    system = RUTA_PROMPT.read_text(encoding="utf-8")
    mensajes = [{"role": "user", "content": entrada.model_dump_json()}]

    total_in = total_out = 0
    latencia_total = 0.0
    ultimos_errores: list[ErrorCampo] = []

    for intento in range(1 + MAX_REINTENTOS):
        # 2) Llamada real con manejo de errores de API
        try:
            texto, uso = llamar_modelo(system, mensajes)
        except groq.RateLimitError as e:
            return _error_api("LIMITE_DE_USO", str(e))
        except groq.APIConnectionError as e:
            return _error_api("SIN_CONEXION", str(e))
        except groq.APIStatusError as e:
            return _error_api(f"HTTP_{e.status_code}", str(e))
        except groq.APIError as e:
            return _error_api("ERROR_API", str(e))

        total_in += uso["input_tokens"]
        total_out += uso["output_tokens"]
        latencia_total += uso["latencia_ms"]

        # 3) Validar la salida contra el contrato
        try:
            salida = Salida.model_validate(extraer_json(texto))
        except (json.JSONDecodeError, ValidationError) as e:
            if isinstance(e, ValidationError):
                ultimos_errores = errores_de_validacion(e)
            else:
                ultimos_errores = [
                    ErrorCampo(
                        campo="(raiz)",
                        mensaje="La salida no es JSON valido",
                        tipo="json_invalid",
                    )
                ]
            print(
                f"[intento {intento + 1}] salida invalida: "
                + "; ".join(f"{x.campo}: {x.mensaje}" for x in ultimos_errores),
                file=sys.stderr,
            )
            # Auto-corrección: devolvemos el error estructurado al modelo
            mensajes.append({"role": "assistant", "content": texto})
            mensajes.append(
                {
                    "role": "user",
                    "content": (
                        "Tu respuesta no cumple el contrato. Errores: "
                        + json.dumps([x.model_dump() for x in ultimos_errores], ensure_ascii=False)
                        + ". Responde de nuevo SOLO con el JSON corregido."
                    ),
                }
            )
            continue

        metricas = Metricas(
            input_tokens=total_in,
            output_tokens=total_out,
            costo_usd=costo_usd(total_in, total_out),
            latencia_ms=round(latencia_total, 1),
            intentos=intento + 1,
        )
        return Resultado(ok=True, salida=salida, metricas=metricas)

    # 4) Agotados los reintentos: error estructurado, nunca traceback
    return Resultado(
        ok=False,
        error={
            "codigo": "SALIDA_INVALIDA",
            "errores": [x.model_dump() for x in ultimos_errores],
        },
        metricas=Metricas(
            input_tokens=total_in,
            output_tokens=total_out,
            costo_usd=costo_usd(total_in, total_out),
            latencia_ms=round(latencia_total, 1),
            intentos=1 + MAX_REINTENTOS,
        ),
    )


def _error_api(codigo: str, detalle: str) -> Resultado:
    return Resultado(ok=False, error={"codigo": codigo, "detalle": detalle[:300]})


# ---------------------------------------------------------------- CLI
def _cli() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("consulta", nargs="?")
    ap.add_argument("--id", dest="id_pedido")
    ap.add_argument("--lote", help="JSON con lista de {consulta, id_pedido}")
    ap.add_argument("--csv", help="Ruta CSV para guardar la tabla de medicion")
    args = ap.parse_args()

    if args.lote:
        items = json.loads(Path(args.lote).read_text(encoding="utf-8"))
    elif args.consulta:
        items = [{"consulta": args.consulta, "id_pedido": args.id_pedido}]
    else:
        ap.error("Pasa una consulta o --lote")

    filas = []
    for i, it in enumerate(items, 1):
        r = procesar(it["consulta"], it.get("id_pedido"))
        print(r.model_dump_json(indent=2, exclude_none=True))
        m = r.metricas
        filas.append(
            {
                "#": i,
                "consulta": it["consulta"][:60],
                "valido": r.ok,
                "categoria": r.salida.categoria.value if r.salida else "",
                "requiere_humano": r.salida.requiere_humano if r.salida else "",
                "confianza": r.salida.confianza if r.salida else "",
                "tokens_in": m.input_tokens if m else "",
                "tokens_out": m.output_tokens if m else "",
                "costo_usd": (m.costo_usd if m and m.costo_usd is not None else ""),
                "latencia_ms": m.latencia_ms if m else "",
            }
        )

    if args.csv and filas:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
            w.writeheader()
            w.writerows(filas)
        print(f"Tabla guardada en {args.csv}", file=sys.stderr)


if __name__ == "__main__":
    _cli()