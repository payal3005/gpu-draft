class WebSocketService {
  constructor() {
    this.ws = null;
  }

  connect(onMessage, onStatusChange) {
    onStatusChange('Connecting...');
    
    // Connect to FastAPI WebSocket endpoint
    this.ws = new WebSocket('ws://localhost:8000/ws/simulation');

    this.ws.onopen = () => {
      console.log('WebSocket Connected');
      onStatusChange('Connected');
    };

    this.ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        onMessage(data);
      } catch (err) {
        console.error('Error parsing WebSocket message:', err);
      }
    };

    this.ws.onerror = (error) => {
      console.error('WebSocket Error:', error);
      onStatusChange('Disconnected');
    };

    this.ws.onclose = () => {
      console.log('WebSocket Disconnected');
      onStatusChange('Disconnected');
      // Auto-reconnect after 3 seconds
      setTimeout(() => this.connect(onMessage, onStatusChange), 3000);
    };
  }

  disconnect() {
    if (this.ws) {
      this.ws.close();
    }
  }
}

const wsService = new WebSocketService();
export default wsService;