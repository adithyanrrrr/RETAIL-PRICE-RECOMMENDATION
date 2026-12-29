"""Matplotlib figures. Each function takes data and returns a figure."""
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402  (Figure avoids pyplot memory leaks)

MAIN, ACCENT, GREY = "#0F766E", "#C2410C", "#94A3B8"


def _new(height=3.6):
    figure = Figure(figsize=(8, height), layout="constrained")
    axis = figure.subplots()
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=0.25)
    axis.set_axisbelow(True)
    return figure, axis


def range_bar(low, price, high, competitor):
    figure, axis = _new(1.6)
    axis.hlines(0, low, high, linewidth=10, color=MAIN, alpha=0.3, label="Price range")
    axis.plot(price, 0, "o", markersize=12, color=MAIN, label="Recommended")
    axis.plot(competitor, 0, "D", markersize=9, color=ACCENT, label="Average competitor")
    axis.set_yticks([])
    axis.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.45), frameon=False)
    return figure


def what_if(table, current_average):
    figure, axis = _new()
    axis.plot(table.average_competitor, table.recommended_price, color=MAIN, linewidth=2,
              label="Recommended price")
    axis.plot(table.average_competitor, table.average_competitor, "--", color=GREY,
              label="Equal to competitors")
    axis.axvline(current_average, color=ACCENT, linestyle=":", label="Your inputs")
    axis.set_xlabel("Average competitor price")
    axis.set_ylabel("Price")
    axis.legend(frameon=False)
    return figure


def horizontal_bars(names, values, label):
    figure, axis = _new(max(2.4, 0.4 * len(names) + 0.8))
    axis.barh(list(names), list(values), color=MAIN)
    axis.invert_yaxis()
    axis.set_xlabel(label)
    return figure


def line(x, y, x_label, y_label):
    figure, axis = _new()
    axis.plot(x, y, marker="o", color=MAIN)
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    figure.autofmt_xdate()
    return figure


def histogram(values, label):
    figure, axis = _new()
    axis.hist(values, bins=30, color=MAIN)
    axis.set_xlabel(label)
    axis.set_ylabel("Rows")
    return figure


def actual_vs_predicted(actual, predicted):
    figure, axis = _new(4.2)
    axis.scatter(actual, predicted, s=18, alpha=0.65, color=MAIN)
    top = max(max(actual), max(predicted))
    axis.plot([0, top], [0, top], "--", color=GREY)
    axis.set_xlabel("Actual price")
    axis.set_ylabel("Predicted price")
    return figure
