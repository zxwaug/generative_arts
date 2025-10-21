# Generative arts

## Programming Reaction Diffusion Models

[Video Tutorial](https://www.youtube.com/watch?v=COMvgTLTw6g)

### Gray-Scott Model of Reaction-diffusion

$$
\begin{equation}

A_{t+1} = A_t + D_A \nabla^2 A_t - A_t B_{t}^{2} + f(1-A_t)

\end{equation}
$$

$$
\begin{equation}

B_{t+1} = B_t + D_A \nabla^2 B_t + A_t B_{t}^{2} + (f + k)B_t

\end{equation}

$$

Diffusion mechanism

Kernal, Convolutional matrix, mask

![1761030596011](image/notes/1761030596011.png)