import sys

import jmespath_rs
import jmespath_rs.ast
import jmespath_rs.compat
import jmespath_rs.exceptions
import jmespath_rs.functions
import jmespath_rs.lexer
import jmespath_rs.parser
import jmespath_rs.visitor

# Preserve real upstream `jmespath` modules (if installed) before aliasing for `tests/upstream/`.
REAL_JMESPATH_MODULES = {}
try:
    import jmespath as _real_jmespath  # type: ignore[import-untyped]
    import jmespath.ast as _real_ast  # type: ignore[import-untyped]
    import jmespath.compat as _real_compat  # type: ignore[import-untyped]
    import jmespath.exceptions as _real_exc  # type: ignore[import-untyped]
    import jmespath.functions as _real_fn  # type: ignore[import-untyped]
    import jmespath.lexer as _real_lex  # type: ignore[import-untyped]
    import jmespath.parser as _real_parser  # type: ignore[import-untyped]
    import jmespath.visitor as _real_vis  # type: ignore[import-untyped]

    REAL_JMESPATH_MODULES = {
        "jmespath": _real_jmespath,
        "jmespath.ast": _real_ast,
        "jmespath.compat": _real_compat,
        "jmespath.exceptions": _real_exc,
        "jmespath.functions": _real_fn,
        "jmespath.lexer": _real_lex,
        "jmespath.parser": _real_parser,
        "jmespath.visitor": _real_vis,
    }
except ImportError:
    pass

ALIASED_JMESPATH_MODULES = {
    "jmespath": jmespath_rs,
    "jmespath.ast": jmespath_rs.ast,
    "jmespath.compat": jmespath_rs.compat,
    "jmespath.exceptions": jmespath_rs.exceptions,
    "jmespath.functions": jmespath_rs.functions,
    "jmespath.lexer": jmespath_rs.lexer,
    "jmespath.parser": jmespath_rs.parser,
    "jmespath.visitor": jmespath_rs.visitor,
}

# Route all unmodified upstream tests (`tests/upstream/`) directly to `jmespath_rs`.
sys.modules.update(ALIASED_JMESPATH_MODULES)
