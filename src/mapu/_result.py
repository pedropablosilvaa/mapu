"""The type of results that have several parts."""


class Result(dict):
    """
    A dict whose items are also attributes.

    ``result["points"]`` and ``result.points`` are the same. Characters that
    names cannot have become underscores: ``result.F_Model`` is
    ``result["F.Model"]``. Keys that are dict methods, such as "values", need
    brackets.

    Tests of significance always have "statistic", "p_value" and "permutations",
    besides the names that vegan gives them.
    """

    def __getattr__(self, name):
        if name in self:
            return self[name]
        for key in self:
            if isinstance(key, str) and name == _identifier(key):
                return self[key]
        raise AttributeError(f"no {name!r} in this result; it has {list(self)}")

    def __dir__(self):
        names = [_identifier(key) for key in self if isinstance(key, str)]
        return [*super().__dir__(), *names]

    def __reduce__(self):
        # Plain dicts of the items, so that attributes are not looked up
        return type(self), (dict(self),)

    def copy(self):
        return type(self)(self)


def _identifier(key: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in key)
