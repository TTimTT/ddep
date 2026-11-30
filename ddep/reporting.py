"""
Plotly figures to monitor the training and inspect the learned weights.

- ``DebugFigure``   : live loss/accuracy curves (to display in a Jupyter notebook).
- ``WeightsFigure`` : the complex weights of a model drawn as arrows in the complex plane.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.express.colors import sample_colorscale, cyclical

__fontsize__ = 12


class DebugFigure(go.FigureWidget):
    """Live training figure: loss (left axis) and accuracy (right axis) versus epochs.

    It contains 4 traces, in this order (the index is used by ``update_traces``):
        0: Training Loss, 1: Training Accuracy, 2: Validation Loss, 3: Validation Accuracy

    Being a ``FigureWidget``, it refreshes automatically in a notebook when data is appended.
    """

    def __init__(self):
        """Create the empty figure with its two y-axes and four traces."""
        super().__init__()

        # Single plot with a secondary y-axis (loss on the left, accuracy on the right)
        make_subplots(figure=self, rows=1, cols=1, specs=[[{"secondary_y": True}]])
        self.update_layout(
            template="plotly_white",
            width=600,
            height=600,
        )
        self.update_xaxes(title_text="<b>Epochs</b>", row=1, col=1)

        # Set y-axes titles
        self.update_yaxes(
            range=[-0.1, 2.5], title_text="<b>Loss</b>", row=1, col=1, secondary_y=False
        )
        self.update_yaxes(
            range=[-0.1, 1], title_text="<b>Accuracy</b>", row=1, col=1, secondary_y=True
        )

        # The order of registration defines the trace indices 0..3
        self.register_traces("Training Loss", secondary_y=False)
        self.register_traces("Training Accuracy", secondary_y=True)
        self.register_traces("Validation Loss", secondary_y=False)
        self.register_traces("Validation Accuracy", secondary_y=True)

        # Change font for presentation
        self.update_layout(
            xaxis=dict(
                title=dict(font=dict(family="Arial", size=__fontsize__, color="black")),
                tickfont=dict(family="Arial", size=__fontsize__, color="black"),
            ),
            yaxis=dict(
                title=dict(font=dict(family="Arial", size=__fontsize__, color="black")),
                tickfont=dict(family="Arial", size=__fontsize__, color="black"),
            ),
            yaxis2=dict(
                title=dict(font=dict(family="Arial", size=__fontsize__, color="black")),
                tickfont=dict(family="Arial", size=__fontsize__, color="black"),
            ),
            legend=dict(
                font=dict(family="Arial", size=__fontsize__, color="black"),
            ),
        )

    def register_traces(self, label, secondary_y):
        """Add an empty line trace.

        :param label: name shown in the legend
        :type label: str
        :param secondary_y: True to plot it against the right (accuracy) axis
        :type secondary_y: bool
        """
        self.add_trace(
            go.Scatter(x=[], y=[], name=label, legendgroup="1"),
            row=1,
            col=1,
            secondary_y=secondary_y,
        )

    def update_traces(self, idd, epoch, loss, accuracy):
        """Append one point to a (loss, accuracy) pair of traces.

        :param idd: index of the loss trace: 0 for training, 2 for validation
                    (the matching accuracy trace is ``idd + 1``)
        :type idd: int
        :param epoch: x value
        :param loss: loss value
        :param accuracy: accuracy value
        """
        self.data[idd].x += (epoch,)
        self.data[idd].y += (loss,)
        self.data[idd + 1].x += (epoch,)
        self.data[idd + 1].y += (accuracy,)


class WeightsFigure(go.Figure):
    """Draw each complex weight as an arrow from the origin in the complex plane.

    The arrow colour encodes the phase (angle) of the weight. A dotted half-circle of radius equal to
    the median imaginary part is drawn as a visual reference.
    """

    def __init__(self, model):
        """
        :param model: a model exposing a ``_weight`` complex tensor (e.g. a ``DDEP`` network;
                      for ``MultiDDEP`` pass one of its sub-networks)
        """
        super().__init__()
        data = model._weight.detach().cpu().numpy()
        scale = np.median(data.imag)  # radius of the reference circle

        # To trace the cirle (upper half only)
        x = np.linspace(-scale, scale, 100)
        y = np.sqrt(scale**2 - x**2)
        self.add_trace(go.Scatter(x=x, y=y, line=dict(color="black", width=1, dash="dot")))

        for k, d in enumerate(data):
            # Colour picked on a cyclic HSV scale according to the phase of the weight
            c = sample_colorscale(
                cyclical.HSV, samplepoints=float(np.angle(d) + np.pi) / (2 * np.pi)
            )[0]
            # Arrow from 0 to d; the colour bar is only shown once (for the first weight)
            self.add_trace(
                go.Scatter(
                    x=[0, d.real],
                    y=[0, d.imag],
                    line=dict(color=c),
                    marker=dict(
                        size=10,
                        symbol="arrow-bar-up",
                        angleref="previous",
                        color=np.angle(d),
                        colorscale="hsv",
                        cmin=-np.pi,
                        cmax=np.pi,
                        showscale=not k,
                        colorbar=dict(len=0.75, title=dict(text=r"Angle detuning", side="right")),
                    ),
                )
            )

        # Fixed axis ranges; the imaginary axis is placed in the middle of the plot
        self.update_layout(
            xaxis=dict(range=[-12, 12], zeroline=True, title=r"Re(w)"),
            yaxis=dict(range=[-0.1, 15], anchor="free", position=0.5, title=r"Im(w)"),
            template="plotly_white",
            title_text="Weights distribution",
            width=800,
            height=600,
            showlegend=False,
        )
